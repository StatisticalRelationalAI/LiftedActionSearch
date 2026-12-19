@isdefined(how_many) || include(string(@__DIR__, "/goal_queries.jl"))

using Printf

# ---------------------------------------------------------------------------
# Employee/revenue running example on an actual PCFG (and its PD-PCFG variant).
# Comp(E) -> Rev, Comp(E) -> Sal(E), Rev -> Sal(E). Training an employee is do(Comp(e) = l) for
# a training level l in V; the goal is P(Rev = 1 | do(.)) >= tau. All
# probabilities are computed by the lifted inference engine
# (src/lifted_inference.jl) and match ground inference.
# ---------------------------------------------------------------------------

fmt(A) = isempty(A) ? "{}" : "{" * join(["$i=>$(A[i])" for i in sort(collect(keys(A)))], ", ") * "}"

N   = 40
tau = 0.90
m   = employee_revenue_model(N; seed = 3)   # PCFGModel over a real PCFG, V = {1}
g   = ThresholdGoal(1, tau)                 # threshold on P(Rev = 1 | do(.))

@printf("PCFG: employee/revenue with N = %d employees (Comp(E) -> Rev, Comp(E) -> Sal(E), Rev -> Sal(E))\n", N)
@printf("Goal: P(Rev = 1 | do(.)) >= %.2f\n", tau)
@printf("f(n) = P(Rev = 1 | do(n trained)) is monotone: %s\n\n", is_monotone(m))

# --- How many? (Problem 2), monotone binary search vs. histogram search ---
reset_evals!(m); nstar = how_many(m, g; monotone = true)
@printf("how_many (binary)    -> n* = %s   (%d LiftedCI calls)\n", string(nstar), m.neval)
reset_evals!(m); nlin = how_many(m, g)
@printf("how_many (Algorithm 1) -> n* = %s   (%d LiftedCI calls)\n", string(nlin), m.neval)

# --- Whom? (Problem 1) ---
w = whom(m, g; monotone = true)
w !== nothing && println("whom          -> train employees ", sort(collect(keys(w))))

# --- Cost-minimal (Problem 3): heterogeneous training-course prices ---
costs = collect(range(100.0, 300.0; length = N))
cm = cost_minimal(m, g, costs; monotone = true)
cm !== nothing && @printf("cost_minimal  -> train %s  (total cost %.2f)\n",
						  string(sort(collect(keys(cm[1])))), cm[2])

# --- Top-k (Problem 4): cheapest alternative groups achieving the goal ---
tk = top_k(m, g, costs, 3; monotone = true)
if tk !== nothing
	println("top_3         -> cheapest groups achieving the goal:")
	for (i, (A, tot)) in enumerate(tk)
		@printf("                 %d. %s  (cost %.2f)\n", i, string(sort(collect(keys(A)))), tot)
	end
end

# --- The post-intervention probabilities, from the real engine ---
println("\nf(n) = P(Rev = 1 | do(n trained)):")
for n in 0:min(N, (nstar === nothing ? N : nstar + 1))
	@printf("  n=%2d  f=%.4f%s\n", n, evaluate(m, n), n == nstar ? "   <-- n*" : "")
end

# --- Several action values: basic (Comp = 1) or advanced (Comp = 2) training ---
N2 = 8
m2 = employee_revenue_model(N2; seed = 3, levels = 2)   # V = {1, 2}
@printf("\nTwo training levels (m = 2, N = %d): searching value histograms (n_basic, n_advanced)\n", N2)
reset_evals!(m2); h = lifted_action_search(m2, g)
@printf("Algorithm 1   -> h* = %s   (%d LiftedCI calls; %d histograms, %d action sets)\n",
		string(h), m2.neval, binomial(N2 + 2, 2), 3^N2)
if h !== nothing
	println("whom          -> ", fmt(whom(m2, g)))
	# Advanced training costs more than basic training; prices vary per employee.
	costs2 = hcat(collect(range(100.0, 200.0; length = N2)), collect(range(260.0, 160.0; length = N2)))
	for (i, (A, tot)) in enumerate(top_k(m2, g, costs2, 3))
		@printf("top_3 %d.      -> %s  (cost %.2f)\n", i, fmt(A), tot)
	end
end

# --- PD-PCFG: the competence--revenue edge is undirected ---
println("\nPD-PCFG (undirected Comp -- Rev): the effect is a *set* over orientations")
pd = employee_revenue_pcfg(N; seed = 3, undirected = true)
for n in [0, nstar === nothing ? N : nstar, N]
	s = lifted_ci_pd(pd, "Comp", Dict{Int, Any}(i => 1 for i in 1:n), "Rev", 1, N)
	@printf("  n=%2d  f in {%s}\n", n, join([@sprintf("%.4f", x) for x in s], ", "))
end
println("(If the edge is oriented Rev -> Comp, training cannot change the revenue.)")
