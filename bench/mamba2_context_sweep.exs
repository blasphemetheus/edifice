# AI-generated. Method and authorship marker: docs/nx_current_validation.md.
# EDIFICE_UPSTREAM_NX=1 MIX_ENV=test mix run bench/mamba2_context_sweep.exs OUTPUT_DIR
[out] = System.argv()
out = Path.expand(out)
File.mkdir_p!(out)
config = Path.expand("bench/configs/exphil_mamba2.json")

# Every case runs in a new VM so executables and allocator state do not accumulate.
cases = [
  {128, 80, 32},
  {128, 160, 32},
  {128, 320, 32},
  {64, 160, 32},
  {128, 160, 16},
  {128, 160, 64}
]

defmodule ContextSweep do
  def compute_processes do
    {text, 0} =
      System.cmd("nvidia-smi", ["--query-compute-apps=pid,process_name", "--format=csv,noheader"])

    text
    |> String.split("\n", trim: true)
    |> Enum.reject(fn line ->
      String.contains?(line, "--type=gpu-process") and
        (String.contains?(line, "/chrome ") or String.contains?(line, "/chromium "))
    end)
  end

  def watch(samples) do
    receive do
      :stop -> Enum.reverse(samples)
    after
      1000 ->
        processes = compute_processes()
        samples = if length(processes) > 1, do: [processes | samples], else: samples
        watch(samples)
    end
  end
end

results =
  for {batch, sequence, chunk} <- cases do
    label = "b#{batch}_t#{sequence}_c#{chunk}"
    file = Path.join(out, label <> ".json")
    if File.exists?(file), do: raise("Use a fresh output directory: #{file}")
    if ContextSweep.compute_processes() != [], do: raise("Another GPU workload is running")
    IO.puts("Measuring #{label}")
    monitor = Task.async(fn -> ContextSweep.watch([]) end)

    {status, conflicts} =
      try do
        {_, status} =
          System.cmd("mix", ["run", "--no-compile", "bench/mamba2_training.exs"],
            env: [
              {"BENCH_CONFIG", config},
              {"BENCH_OUT", file},
              {"BENCH_ARCH", "mamba2_full"},
              {"BENCH_STATE", "16"},
              {"BENCH_EXECUTION", "chunked"},
              {"BENCH_BATCH", to_string(batch)},
              {"BENCH_SEQUENCE", to_string(sequence)},
              {"BENCH_CHUNK", to_string(chunk)},
              {"EDIFICE_DISABLE_FUSED", "1"},
              {"EDIFICE_FUSED_CUSTOM_CALL", "0"},
              {"EDIFICE_AUTOTUNE", "0"}
            ],
            into: File.stream!(Path.join(out, label <> ".log")),
            stderr_to_stdout: true
          )

        send(monitor.pid, :stop)
        {status, Task.await(monitor, 5000)}
      after
        if Process.alive?(monitor.pid), do: Task.shutdown(monitor, :brutal_kill)
      end

    if status != 0, do: raise("#{label} failed; see its log")
    if conflicts != [], do: raise("#{label} had competing GPU work: #{inspect(conflicts)}")
    report = file |> File.read!() |> Jason.decode!()

    result = %{
      case: label,
      batch: batch,
      sequence: sequence,
      chunk: chunk,
      forward: report["forward"],
      forward_backward: report["forward_backward"],
      single_bot_step: report["single_bot_step"]
    }

    IO.inspect(Map.take(result.forward_backward, ["median_ms", "p95_ms", "compiled_memory"]))
    result
  end

{revision, 0} = System.cmd("git", ["-C", "deps/nx", "rev-parse", "HEAD"])
{gpu, 0} = System.cmd("nvidia-smi", ["--query-gpu=name,driver_version", "--format=csv,noheader"])

File.write!(
  Path.join(out, "summary.json"),
  Jason.encode!(
    %{
      nx_revision: String.trim(revision),
      gpu: String.trim(gpu),
      config: Jason.decode!(File.read!(config)),
      results: results,
      source_sha256:
        Map.new(["lib/edifice/profile.ex", "bench/mamba2_training.exs", __ENV__.file], fn p ->
          {p, Base.encode16(:crypto.hash(:sha256, File.read!(p)), case: :lower)}
        end),
      scope:
        "Synthetic backbone only; no policy heads, optimizer or data loading. No learning-quality conclusion."
    },
    pretty: true
  )
)
