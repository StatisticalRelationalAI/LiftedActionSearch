# Compute the goal probability f(h) = P(Rev = 1 | do(A_h)) with the lifted engine
# (LiftedCI) on the instances with N = 20 that are shown
# in the goal-probability figure of the paper:
#   m = 1: f(n) for n = 0..N on all five instances (model seeds 1..5),
#   m = 2: f(h) for all histograms with |h| <= 8 on the instance with model seed 1.
# Output: results/goal_values.csv with columns m, seed, N, n1, n2, f (n2 = 0 for m = 1).
#
# Usage: julia --project=. src/goal_values.jl

@isdefined(lifted_action_search) || include(string(@__DIR__, "/action_search.jl"))

const N = 20
const MAX_SIZE_M2 = 8

open(string(@__DIR__, "/../results/goal_values.csv"), "w") do io
	println(io, "m,seed,N,n1,n2,f")
	for seed in 1:5
		model = employee_revenue_model(N; seed = seed, levels = 1)
		for n in 0:N
			println(io, "1,$seed,$N,$n,0,", evaluate(model, [n]))
		end
	end
	model = employee_revenue_model(N; seed = 1, levels = 2)
	for c in 0:MAX_SIZE_M2, h in histograms(c, 2)
		println(io, "2,1,$N,$(h[1]),$(h[2]),", evaluate(model, h))
	end
end
println("Wrote results/goal_values.csv")
