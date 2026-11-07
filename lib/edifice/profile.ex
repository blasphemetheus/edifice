defmodule Edifice.Profile do
  # EXLA is optional; retain undefined-function checks when it is installed.
  unless Code.ensure_loaded?(EXLA) do
    @compile {:no_warn_undefined, [EXLA, EXLA.Client, EXLA.Executable]}
  end

  @moduledoc """
  Graph-level profiling for Edifice models compiled with EXLA.

  Wraps EXLA's telemetry events and memory statistics to provide
  compilation time, inference latency, and memory usage reporting.

  ## Usage

      # Profile a model's compilation + inference
      Edifice.Profile.run(:min_gru,
        embed_dim: 256,
        hidden_size: 256,
        seq_len: 32,
        batch_size: 1,
        warmup: 2,
        iterations: 10
      )

      # Profile with telemetry event logging
      Edifice.Profile.attach_telemetry()
      # ... run EXLA compilations ...
      Edifice.Profile.detach_telemetry()

      # Get EXLA memory stats
      Edifice.Profile.memory_stats()
  """

  require Logger

  @doc """
  Measure a tensor function with its supplied arguments.

  Compiles once with `cache: false`, outside the warm execution timer. Each
  execution waits for every output tensor by reading at most one element;
  timings include dispatch and these small host transfers. Inputs should already
  be on the intended backend if input-transfer time is to be excluded.

  Supply `:validate` with a one-argument function to check one completed result
  before warmup, outside all timers. Raise from that function to reject a case.

  Options are `:compiler` (defaults to `Nx.Defn.Evaluator`), `:compiler_options`,
  `:warmup` (3), `:iterations` (10), and `:inspect` (true). With a recent EXLA,
  inspection separately compiles the same function to obtain executable memory
  and cost estimates. That extra compilation is outside the reported timers.
  These estimates are not allocator reservations or measured peak GPU memory.
  Older EXLA versions return `nil` inspection fields.
  """
  def measure(fun, args, opts \\ []) do
    warmup = Keyword.get(opts, :warmup, 3)
    iterations = Keyword.get(opts, :iterations, 10)
    validate_counts!(warmup, iterations)
    compiler = Keyword.get(opts, :compiler) || Nx.Defn.Evaluator
    compiler_opts = Keyword.get(opts, :compiler_options, [])
    compile_opts = Keyword.merge(compiler_opts, compiler: compiler, cache: false)

    {compile_us, compiled} = :timer.tc(fn -> Nx.Defn.compile(fun, args, compile_opts) end)
    Enum.each(args, &synchronize/1)

    if validate = opts[:validate], do: validate.(synchronize(apply(compiled, args)))

    for _ <- List.duplicate(:warmup, warmup), do: synchronize(apply(compiled, args))

    times =
      for _ <- 1..iterations do
        {us, _} = :timer.tc(fn -> synchronize(apply(compiled, args)) end)
        us / 1_000.0
      end
      |> Enum.sort()

    mean = Enum.sum(times) / iterations
    variance = Enum.sum(Enum.map(times, &((&1 - mean) * (&1 - mean)))) / iterations

    inspection =
      if compiler == EXLA and Keyword.get(opts, :inspect, true) and
           Code.ensure_loaded?(EXLA) and function_exported?(EXLA, :to_executable, 3) do
        executable =
          apply(EXLA, :to_executable, [fun, args, Keyword.put(compiler_opts, :cache, false)])

        %{
          compiled_memory: apply(EXLA.Executable, :memory_stats, [executable]),
          cost_analysis: apply(EXLA.Executable, :cost_analysis, [executable])
        }
      else
        %{compiled_memory: nil, cost_analysis: nil}
      end

    Map.merge(inspection, %{
      compile_time_ms: compile_us / 1_000.0,
      p50_ms: percentile(times, 0.5),
      p95_ms: percentile(times, 0.95),
      mean_ms: mean,
      min_ms: hd(times),
      max_ms: List.last(times),
      std_ms: :math.sqrt(variance),
      samples_ms: times,
      iterations: iterations,
      compiler: compiler,
      synchronization: :one_element_per_output
    })
  end

  @doc "Wait for every tensor in a container without copying full device outputs."
  def synchronize(container) do
    Nx.Defn.Composite.traverse(container, fn tensor ->
      Nx.to_binary(tensor, limit: 1)
      tensor
    end)
  end

  defp validate_counts!(warmup, iterations) do
    unless is_integer(warmup) and warmup >= 0 and is_integer(iterations) and iterations > 0,
      do: raise(ArgumentError, "warmup must be nonnegative and iterations must be positive")
  end

  @telemetry_handler_id "edifice-profile"

  @doc """
  Attach a telemetry handler that logs EXLA compilation events.

  Logs eval_time, compile_time, and total_time for each JIT compilation.
  Call `detach_telemetry/0` to remove the handler.
  """
  def attach_telemetry do
    :telemetry.attach(
      @telemetry_handler_id,
      [:exla, :compilation],
      &handle_telemetry_event/4,
      %{events: []}
    )
  end

  @doc """
  Detach the EXLA compilation telemetry handler.
  """
  def detach_telemetry do
    :telemetry.detach(@telemetry_handler_id)
  end

  defp handle_telemetry_event([:exla, :compilation], measurements, metadata, _config) do
    eval_ms = measurements[:eval_time] / 1_000
    compile_ms = measurements[:compile_time] / 1_000
    total_ms = measurements[:total_time] / 1_000

    Logger.info(
      "[EXLA compile] eval=#{Float.round(eval_ms, 1)}ms " <>
        "compile=#{Float.round(compile_ms, 1)}ms " <>
        "total=#{Float.round(total_ms, 1)}ms " <>
        "key=#{inspect(metadata[:key])}"
    )
  end

  @doc """
  Get EXLA memory statistics for the default client.

  Returns a map with `:allocated` and `:peak` in bytes, or an error
  if EXLA is not available.
  """
  def memory_stats(client_name \\ :default) do
    if Code.ensure_loaded?(EXLA.Client) do
      try do
        client = EXLA.Client.fetch!(client_name)
        EXLA.Client.get_memory_statistics(client)
      rescue
        _ -> {:error, :client_not_available}
      end
    else
      {:error, :exla_not_loaded}
    end
  end

  @doc """
  Profile compilation and inference for an Edifice architecture.

  ## Options

    - `:embed_dim` - Embedding dimension (default: 64)
    - `:hidden_size` - Hidden size (default: 64)
    - `:seq_len` - Sequence length (default: 32)
    - `:batch_size` - Batch size (default: 1)
    - `:warmup` - Number of warmup iterations (default: 2)
    - `:iterations` - Number of timed iterations (default: 10)
    - `:compiler` - Compiler module (default: evaluator for forward modes; eager for step)
    - `:compiler_options` - Compiler options, such as `client: :cuda`
    - `:inspect` - Collect executable memory/cost estimates where supported (default: true)

  ## Modes

  `mode: :forward_backward` measures the backbone and gradients of a synthetic
  weighted output loss. It excludes policy heads, data loading and optimizer work.
  Forward modes pass architecture options through to the builder and separate
  compilation from synchronized warm execution. `p50_ms` and `p95_ms` describe
  completed calls, including small output reads.

  With `mode: :step` (architectures implementing `Edifice.Stateful` only),
  profiles per-frame `step/3` latency instead of full-sequence forwards:
  batch defaults to 1, and the result reports `init_ms`, `p50_step_ms`,
  `p95_step_ms`, `mean_step_ms`, `max_step_ms`, `compile_time_ms`, and `state_bytes` (the
  recurrent state's memory footprint — what a netplay rollback snapshot
  costs). `init_ms` measures state initialization; `compile_time_ms` separately
  measures step compilation (zero for eager execution). Any architecture build option (e.g. `:state_size`, `:num_layers`)
  passes through. This is the harness for picking a 60 FPS bot backbone:
  the budget is 16.67 ms/frame.

  ## Returns

    A map with profiling results:
    - `:compile_time_ms` - Time to compile the model (ms)
    - `:mean_inference_ms` - Mean inference latency (ms)
    - `:min_inference_ms` - Min inference latency (ms)
    - `:max_inference_ms` - Max inference latency (ms)
    - `:std_inference_ms` - Std dev of inference latency (ms)
    - `:param_count` - Total number of parameters
    - `:output_shape` - Shape of model output

    (or the step-mode map described above when `mode: :step`)
  """
  def run(arch, opts \\ []) do
    case Keyword.get(opts, :mode, :forward) do
      :step -> run_step(arch, opts)
      :forward -> run_forward(arch, opts)
      :forward_backward -> run_forward(arch, opts)
      other -> raise ArgumentError, "unknown profile mode #{inspect(other)}"
    end
  end

  defp run_forward(arch, opts) do
    batch_size = Keyword.get(opts, :batch_size, 1)
    seq_len = Keyword.get(opts, :seq_len, 32)

    build_opts =
      opts
      |> Keyword.drop([
        :mode,
        :warmup,
        :iterations,
        :batch_size,
        :compiler,
        :compiler_options,
        :inspect,
        :validate,
        :archs
      ])
      |> Keyword.put_new(:embed_dim, 64)
      |> Keyword.put_new(:hidden_size, 64)
      |> Keyword.put_new(:seq_len, seq_len)

    embed_dim = Keyword.fetch!(build_opts, :embed_dim)
    model = Edifice.build(arch, build_opts)
    {init_fn, predict_fn} = Axon.build(model)
    template = %{"state_sequence" => Nx.template({batch_size, seq_len, embed_dim}, :f32)}
    params = init_fn.(template, Axon.ModelState.empty())
    {input, _key} = Nx.Random.uniform(Nx.Random.key(42), shape: {batch_size, seq_len, embed_dim})
    inputs = %{"state_sequence" => input}

    fun =
      if Keyword.get(opts, :mode) == :forward_backward do
        fn params, inputs ->
          Nx.Defn.value_and_grad(params, fn params ->
            output = predict_fn.(params, inputs)
            # A nonconstant objective even when the backbone ends in normalization.
            Nx.mean(Nx.multiply(output, Nx.sin(Nx.iota(Nx.shape(output), type: :f32))))
          end)
        end
      else
        predict_fn
      end

    measured = measure(fun, [params, inputs], Keyword.put_new(opts, :warmup, 2))
    output = predict_fn.(params, inputs)

    Map.merge(measured, %{
      arch: arch,
      mode: Keyword.get(opts, :mode, :forward),
      mean_inference_ms: measured.mean_ms,
      min_inference_ms: measured.min_ms,
      max_inference_ms: measured.max_ms,
      std_inference_ms: measured.std_ms,
      param_count: count_params(params),
      output_shape: Nx.shape(output),
      config: Map.new(Keyword.put(build_opts, :batch_size, batch_size))
    })
  end

  # Per-frame step latency profiling (Edifice.Stateful architectures)
  defp run_step(arch, opts) do
    unless Edifice.Stateful.stateful?(arch) do
      stateful =
        Edifice.list_architectures()
        |> Enum.filter(&Edifice.Stateful.stateful?/1)
        |> Enum.join(", ")

      raise ArgumentError,
            "#{inspect(arch)} does not implement Edifice.Stateful — step-mode " <>
              "profiling supports: #{stateful}"
    end

    batch_size = Keyword.get(opts, :batch_size, 1)
    warmup = Keyword.get(opts, :warmup, 10)
    iterations = Keyword.get(opts, :iterations, 200)
    validate_counts!(warmup, iterations)
    compiler = Keyword.get(opts, :compiler)

    build_opts =
      opts
      |> Keyword.drop([
        :mode,
        :warmup,
        :iterations,
        :batch_size,
        :compiler,
        :compiler_options,
        :inspect,
        :archs,
        :seq_len
      ])
      |> Keyword.put_new(:embed_dim, 64)
      |> Keyword.put_new(:hidden_size, 64)
      |> then(fn o ->
        # GatedSSM can only be stepped in its causal scan mode
        if arch == :gated_ssm, do: Keyword.put_new(o, :scan_mode, :causal), else: o
      end)

    embed_dim = Keyword.fetch!(build_opts, :embed_dim)

    # Build once (tiny seq_len — only needed to initialize params)
    model = Edifice.build(arch, Keyword.put(build_opts, :seq_len, 4))
    {init_fn, _predict_fn} = Axon.build(model)
    template = %{"state_sequence" => Nx.template({batch_size, 4, embed_dim}, :f32)}
    params = init_fn.(template, Axon.ModelState.empty())
    param_count = count_params(params)

    {init_us, state} =
      :timer.tc(fn ->
        Edifice.init_state(arch, params, build_opts ++ [batch_size: batch_size])
        |> synchronize()
      end)

    state_bytes = state_byte_size(state)

    # Pre-materialize every frame BEFORE the timed loop: a fresh frame per
    # step keeps caches honest, but eager per-index slicing must not be
    # timed — on EXLA each distinct slice start compiles its own executable
    # (~10ms), which poisoned the first-profiled arch's numbers until this
    # was hoisted. Slice on BinaryBackend (no compilation), then move each
    # frame to the active backend.
    {all_frames, _key} =
      Nx.Random.uniform(Nx.Random.key(42), -1.0, 1.0,
        shape: {warmup + iterations, batch_size, embed_dim}
      )

    all_frames_host = Nx.backend_copy(all_frames, Nx.BinaryBackend)

    frames =
      for i <- 0..(warmup + iterations - 1) do
        all_frames_host
        |> Nx.slice_along_axis(i, 1, axis: 0)
        |> Nx.squeeze(axes: [0])
        |> Nx.backend_copy(Nx.default_backend())
      end

    {warmup_frames, timed_frames} = Enum.split(frames, warmup)

    module = Edifice.module_for(arch)
    fun = &module.step/3

    {compile_us, step} =
      if compiler do
        compile_opts =
          Keyword.merge(Keyword.get(opts, :compiler_options, []),
            compiler: compiler,
            cache: false
          )

        :timer.tc(fn -> Nx.Defn.compile(fun, [params, state, hd(frames)], compile_opts) end)
      else
        {0, fun}
      end

    synchronize({params, state, hd(frames)})

    state =
      Enum.reduce(warmup_frames, state, fn frame, s ->
        {_out, s2} = synchronize(step.(params, s, frame))
        s2
      end)

    {_state, times_rev} =
      Enum.reduce(timed_frames, {state, []}, fn frame, {s, acc} ->
        {us, {_out, s2}} =
          :timer.tc(fn -> synchronize(step.(params, s, frame)) end)

        {s2, [us / 1_000.0 | acc]}
      end)

    times = Enum.sort(times_rev)
    mean = Enum.sum(times) / length(times)

    %{
      arch: arch,
      mode: :step,
      init_ms: Float.round(init_us / 1_000.0, 3),
      compile_time_ms: compile_us / 1_000.0,
      p50_step_ms: Float.round(percentile(times, 0.5), 3),
      p95_step_ms: Float.round(percentile(times, 0.95), 3),
      mean_step_ms: Float.round(mean, 3),
      max_step_ms: Float.round(List.last(times), 3),
      state_bytes: state_bytes,
      synchronization: :one_element_per_output,
      param_count: param_count,
      backend: inspect(Nx.default_backend() |> elem(0)),
      config: %{
        embed_dim: embed_dim,
        hidden_size: Keyword.fetch!(build_opts, :hidden_size),
        batch_size: batch_size,
        iterations: iterations,
        compiler: compiler
      }
    }
  end

  defp percentile(sorted, q) do
    Enum.at(sorted, round(q * (length(sorted) - 1)))
  end

  defp state_byte_size(%Nx.Tensor{} = t), do: Nx.byte_size(t)

  defp state_byte_size(%{} = map) when not is_struct(map) do
    Enum.reduce(map, 0, fn {_k, v}, acc -> acc + state_byte_size(v) end)
  end

  @doc """
  Profile multiple architectures and print a comparison table.

  ## Options

  Same as `run/2`, plus:
    - `:archs` - List of architecture atoms to profile (required)
  """
  def compare(opts \\ []) do
    archs = Keyword.fetch!(opts, :archs)
    profile_opts = Keyword.drop(opts, [:archs])

    results =
      Enum.map(archs, fn arch ->
        IO.write("  Profiling #{arch}...")

        try do
          result = run(arch, profile_opts)

          if result[:mode] == :step do
            IO.puts(" done (p50 #{result.p50_step_ms}ms/step)")
          else
            IO.puts(" done (#{result.mean_inference_ms}ms)")
          end

          result
        rescue
          e ->
            IO.puts(" FAILED: #{Exception.message(e)}")
            %{arch: arch, error: Exception.message(e)}
        end
      end)

    IO.puts("")
    print_table(results)
    results
  end

  @doc """
  Print a formatted comparison table from profile results.

  Dispatches on the results' `:mode` — step-mode results get a per-step
  latency table (p50/p95/max, state bytes) with a backend footer.
  """
  def print_table(results) do
    if Enum.any?(results, &(Map.get(&1, :mode) == :step)) do
      print_step_table(results)
    else
      print_forward_table(results)
    end
  end

  defp print_step_table(results) do
    header =
      String.pad_trailing("Architecture", 25) <>
        String.pad_leading("Init(ms)", 10) <>
        String.pad_leading("p50(ms)", 9) <>
        String.pad_leading("p95(ms)", 9) <>
        String.pad_leading("Max(ms)", 9) <>
        String.pad_leading("State(KB)", 11) <>
        String.pad_leading("Params", 10)

    IO.puts(header)
    IO.puts(String.duplicate("-", String.length(header)))

    Enum.each(results, fn result ->
      if Map.has_key?(result, :error) do
        IO.puts(String.pad_trailing(to_string(result.arch), 25) <> "  ERROR: #{result.error}")
      else
        IO.puts(
          String.pad_trailing(to_string(result.arch), 25) <>
            String.pad_leading(to_string(result.init_ms), 10) <>
            String.pad_leading(to_string(result.p50_step_ms), 9) <>
            String.pad_leading(to_string(result.p95_step_ms), 9) <>
            String.pad_leading(to_string(result.max_step_ms), 9) <>
            String.pad_leading(to_string(Float.round(result.state_bytes / 1_024, 1)), 11) <>
            String.pad_leading(format_params(result.param_count), 10)
        )
      end
    end)

    backend =
      results
      |> Enum.find_value(&Map.get(&1, :backend))
      |> Kernel.||("unknown")

    IO.puts("")

    IO.puts(
      "Backend: #{backend} — timings include output synchronization; re-measure on idle GPU with: " <>
        "EXLA_TARGET=cuda mix run bench/step_latency.exs"
    )
  end

  defp print_forward_table(results) do
    header =
      String.pad_trailing("Architecture", 25) <>
        String.pad_leading("Compile(ms)", 12) <>
        String.pad_leading("Mean(ms)", 10) <>
        String.pad_leading("Min(ms)", 9) <>
        String.pad_leading("Std(ms)", 9) <>
        String.pad_leading("Params", 10)

    IO.puts(header)
    IO.puts(String.duplicate("-", String.length(header)))

    Enum.each(results, fn result ->
      if Map.has_key?(result, :error) do
        IO.puts(
          String.pad_trailing(to_string(result.arch), 25) <>
            "  ERROR: #{result.error}"
        )
      else
        IO.puts(
          String.pad_trailing(to_string(result.arch), 25) <>
            String.pad_leading(to_string(result.compile_time_ms), 12) <>
            String.pad_leading(to_string(result.mean_inference_ms), 10) <>
            String.pad_leading(to_string(result.min_inference_ms), 9) <>
            String.pad_leading(to_string(result.std_inference_ms), 9) <>
            String.pad_leading(format_params(result.param_count), 10)
        )
      end
    end)
  end

  defp count_params(model_state) do
    model_state.data
    |> flatten_params()
    |> Enum.reduce(0, fn {_path, tensor}, acc -> acc + Nx.size(tensor) end)
  end

  defp flatten_params(map) when is_map(map) do
    Enum.flat_map(map, fn
      {key, %Nx.Tensor{} = tensor} ->
        [{key, tensor}]

      {key, inner} when is_map(inner) ->
        flatten_params(inner) |> Enum.map(fn {k, v} -> {"#{key}.#{k}", v} end)

      _ ->
        []
    end)
  end

  defp format_params(count) when count >= 1_000_000, do: "#{Float.round(count / 1_000_000, 1)}M"
  defp format_params(count) when count >= 1_000, do: "#{Float.round(count / 1_000, 1)}K"
  defp format_params(count), do: "#{count}"
end
