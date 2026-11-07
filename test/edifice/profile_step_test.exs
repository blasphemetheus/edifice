defmodule Edifice.ProfileStepTest do
  use ExUnit.Case, async: false

  import ExUnit.CaptureIO
  import Nx.Testing

  @moduletag :stateful

  setup do
    Process.put(:__edifice_force_fallback__, true)
    :ok
  end

  describe "measure/3" do
    test "traces once before warm calls and preserves nested outputs" do
      caller = self()

      fun = fn x ->
        send(caller, :traced)
        %{value: Nx.sin(x), state: {Nx.cos(x), Nx.sum(x)}}
      end

      report =
        Edifice.Profile.measure(fun, [Nx.tensor([0.5, 1.0])],
          warmup: 0,
          iterations: 3,
          validate: fn %{value: value, state: {_, sum}} ->
            assert_all_close(value, Nx.sin(Nx.tensor([0.5, 1.0])))
            assert_equal(sum, Nx.tensor(1.5))
            send(caller, :validated)
          end
        )

      assert_receive :traced
      refute_receive :traced
      assert_receive :validated
      refute_receive :validated
      assert report.iterations == 3
      assert length(report.samples_ms) == 3
      assert report.min_ms <= report.p50_ms
      assert report.p50_ms <= report.p95_ms
      assert report.p95_ms <= report.max_ms
      assert report.compiled_memory == nil
      assert report.compile_time_ms >= 0
    end

    test "rejects invalid measurement counts" do
      for opts <- [[iterations: 0], [iterations: -1], [warmup: -1], [warmup: 0.5]] do
        assert_raise ArgumentError, ~r/iterations must be positive/, fn ->
          Edifice.Profile.measure(&Nx.sin/1, [Nx.tensor(0.5)], opts)
        end
      end
    end

    @tag :exla_only
    test "inspects an EXLA executable and waits for container outputs" do
      client = Application.fetch_env!(:exla, :default_client)
      args = [Nx.tensor([0.5, 1.0], backend: {EXLA.Backend, client: client})]

      report =
        Edifice.Profile.measure(fn x -> {Nx.sin(x), %{state: Nx.cos(x)}} end, args,
          compiler: EXLA,
          compiler_options: [client: client],
          warmup: 1,
          iterations: 3
        )

      assert is_map(report.compiled_memory)
      assert report.compiled_memory.output_size_in_bytes > 0
      assert is_map(report.cost_analysis)
      assert report.synchronization == :one_element_per_output
    end
  end

  describe "forward profiles" do
    test "passes architecture options and supports a nonlinear gradient workload" do
      opts = [
        embed_dim: 8,
        hidden_size: 8,
        head_dim: 4,
        state_size: 2,
        num_layers: 1,
        seq_len: 3,
        batch_size: 1,
        warmup: 0,
        iterations: 1
      ]

      forward = Edifice.Profile.run(:mamba2_full, opts)
      backward = Edifice.Profile.run(:mamba2_full, Keyword.put(opts, :mode, :forward_backward))

      assert forward.output_shape == {1, 8}
      assert forward.config.num_layers == 1
      assert forward.config.state_size == 2
      assert forward.param_count == backward.param_count
      assert backward.mode == :forward_backward
      assert backward.mean_inference_ms == backward.mean_ms
    end
  end

  describe "run/2 with mode: :step" do
    @tag :exla_only
    test "compiles the step on the explicitly requested client" do
      default = Application.fetch_env!(:exla, :default_client)
      Application.put_env(:exla, :default_client, :missing_profile_test_client)
      on_exit(fn -> Application.put_env(:exla, :default_client, default) end)

      report =
        Edifice.Profile.run(:min_gru,
          mode: :step,
          embed_dim: 8,
          hidden_size: 8,
          num_layers: 1,
          dropout: 0.0,
          warmup: 0,
          iterations: 2,
          compiler: EXLA,
          compiler_options: [client: default]
        )

      assert report.compile_time_ms > 0
      assert report.synchronization == :one_element_per_output
      assert report.p95_step_ms >= report.p50_step_ms
    end

    test "returns step-latency stats and state footprint" do
      result =
        Edifice.Profile.run(:min_gru,
          mode: :step,
          embed_dim: 16,
          hidden_size: 16,
          num_layers: 1,
          dropout: 0.0,
          warmup: 2,
          iterations: 5
        )

      assert result.arch == :min_gru
      assert result.mode == :step

      for key <- [:init_ms, :p50_step_ms, :p95_step_ms, :mean_step_ms, :max_step_ms] do
        assert is_number(result[key]) and result[key] >= 0, "#{key} missing or negative"
      end

      # MinGRU state is %{h: [batch=1, num_layers=1, hidden=16]} f32 (4 bytes each)
      assert result.state_bytes == 16 * 4

      # Percentiles must be ordered
      assert result.p50_step_ms <= result.p95_step_ms
      assert result.p95_step_ms <= result.max_step_ms

      assert result.param_count > 0
      assert is_binary(result.backend)
      assert result.config.batch_size == 1
    end

    test "gated_ssm gets scan_mode: :causal injected" do
      result =
        Edifice.Profile.run(:gated_ssm,
          mode: :step,
          embed_dim: 8,
          hidden_size: 8,
          state_size: 4,
          num_layers: 1,
          warmup: 1,
          iterations: 3
        )

      assert result.mode == :step
      # state %{h: [1, 1, 16], conv: [1, 1, 3, 16]} f32 = (16 + 48) * 4
      assert result.state_bytes == (16 + 48) * 4
    end

    test "raises descriptively for non-stateful architectures" do
      err =
        assert_raise ArgumentError, fn ->
          Edifice.Profile.run(:mlp, mode: :step, iterations: 1)
        end

      assert err.message =~ "does not implement Edifice.Stateful"
      assert err.message =~ "min_gru"
    end

    test "compare/1 prints the step table without raising" do
      output =
        capture_io(fn ->
          Edifice.Profile.compare(
            archs: [:min_gru, :gru],
            mode: :step,
            embed_dim: 8,
            hidden_size: 8,
            num_layers: 1,
            dropout: 0.0,
            warmup: 1,
            iterations: 3
          )
        end)

      assert output =~ "p50(ms)"
      assert output =~ "State(KB)"
      assert output =~ "min_gru"
      assert output =~ "re-measure on idle GPU"
    end
  end
end
