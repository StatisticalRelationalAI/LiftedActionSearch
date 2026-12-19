# Scalability experiment on actual (PD-)PCFGs. For each instance we build the
# employee/revenue PCFG with m action values and run the paper's
# LiftedActionSearch (Algorithm 1) using the *lifted* inference engine, and the
# ground baseline using the *ground* (propositional) inference engine. For a
# single action value (m = 1) we additionally run the binary search for monotone
# goals. We record the number of causal-inference calls and
# wall-clock time, validate that all searches return the same minimal number of
# actions, and (where the ground engine is run) that the lifted and ground
# values agree on every value histogram.
#
# Output: results/results.csv with one row per (instance, method).

@isdefined(lifted_action_search) || include(string(@__DIR__, "/action_search.jl"))

using DelimitedFiles
using Printf

const INSTANCE_FILE = string(@__DIR__, "/../instances/instances.csv")
const RESULT_DIR    = string(@__DIR__, "/../results")
const OUT_FILE      = string(RESULT_DIR, "/results.csv")

# The ground baseline enumerates up to (m+1)^N action sets; only run it for small N.
const GROUND_CAP = Dict(1 => 14, 2 => 10)

function timed(f)
	t0 = time_ns()
	result = f()
	return result, (time_ns() - t0) / 1e9
end

card(h) = h === nothing ? -1 : sum(h)

# Largest deviation between the lifted and the ground value over all histograms.
function max_deviation(N::Int, m::Int, s::Int)::Float64
	model = employee_revenue_model(N; seed = s, levels = m)
	maximum(abs(evaluate(model, h) - evaluate_subset(model, realise(model, h)))
			for c in 0:N for h in histograms(c, m))
end

function run_eval()
	isdir(RESULT_DIR) || mkpath(RESULT_DIR)
	data = readdlm(INSTANCE_FILE, ',')
	header = data[1, :]
	rows = data[2:end, :]
	col(name) = findfirst(==(name), header)
	iid, im, iN, is, itau = col("id"), col("m"), col("N"), col("model_seed"), col("tau")

	out = Vector{Any}[]
	push!(out, ["id", "m", "N", "method", "n_star", "ncalls", "seconds", "agree", "max_dev"])

	# Warm up (compile) the engine so the first instance's timing is not polluted.
	for m in 1:2
		mw, gw = employee_revenue_model(4; seed = 1, levels = m), ThresholdGoal(1, 0.85)
		lifted_action_search(mw, gw)
		ground_action_search(mw, gw)
		m == 1 && lifted_action_search(mw, gw; monotone = true)
	end

	for r in 1:size(rows, 1)
		id  = Int(rows[r, iid])
		m   = Int(rows[r, im])
		N   = Int(rows[r, iN])
		s   = Int(rows[r, is])
		tau = Float64(rows[r, itau])
		goal = ThresholdGoal(1, tau)
		fresh() = employee_revenue_model(N; seed = s, levels = m)
		res = Tuple{String, Int, Int, Float64}[]   # (method, |h*|, ncalls, seconds)

		# --- Lifted histogram search (Algorithm 1) ---
		model = fresh()
		h, t = timed(() -> lifted_action_search(model, goal))
		push!(res, ("lifted_linear", card(h), model.neval, t))

		if m == 1
			# --- Lifted, binary search (monotone goals) ---
			model = fresh()
			hb, t = timed(() -> lifted_action_search(model, goal; monotone = true))
			push!(res, ("lifted_binary", card(hb), model.neval, t))
		end

		# --- Ground baseline (real ground inference; small N only) ---
		dev = NaN
		if N <= GROUND_CAP[m]
			model = fresh()
			A, t = timed(() -> ground_action_search(model, goal))
			push!(res, ("ground", A === nothing ? -1 : length(A), model.neval, t))
			dev = max_deviation(N, m, s)
		end

		agree = all(x -> x[2] == card(h), res)
		for (method, n, calls, secs) in res
			push!(out, [id, m, N, method, n, calls, secs, agree, isnan(dev) ? "" : dev])
		end
		@printf("instance %d (m=%d, N=%d, seed=%d): h*=%s agree=%s\n", id, m, N, s, string(h), agree)
	end

	open(OUT_FILE, "w") do io
		writedlm(io, out, ',')
	end
	@printf("Wrote %d result rows to %s\n", length(out) - 1, OUT_FILE)
end

run_eval()
