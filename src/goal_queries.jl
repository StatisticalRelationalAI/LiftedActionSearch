@isdefined(lifted_action_search) || include(string(@__DIR__, "/action_search.jl"))

# All four goal-directed queries are answered by a search over value histograms.
# The "whom?" and "how many?" queries use the cardinality-minimal histogram h*
# returned by Algorithm 1 (`lifted_action_search`). The cost-minimal and top-k
# queries consider *all* histograms achieving the goal, as a cheaper action set may
# contain more actions than h* (Proposition "Cost-Minimal and Top-k Action Sets");
# only the single-value cost-minimal query gets by with h*. Action sets are
# represented as maps from candidate individual (1..N) to the assigned action
# value. Costs are given as an N x m matrix (`costs[i, j]` is the cost of setting
# individual i to the j-th action value), or as a length-N vector if m = 1.

"""
	how_many(model, goal; monotone=false)

Answer the "how many?" query (Problem 2): the minimal number `|h*|` of actions
that achieve `goal`, or `nothing` if infeasible.
"""
function how_many(model::CausalModel, goal::Goal; monotone::Bool=false)
	h = lifted_action_search(model, goal; monotone=monotone)
	return h === nothing ? nothing : sum(h)
end

"""
	whom(model, goal; monotone=false)

Answer the "whom?" query (Problem 1): a cardinality-minimal action set achieving
`goal`. By the search-space collapse (Theorem "Search-Space Collapse"), any action set realising `h*` is
a valid witness, so we return the realisation `A_{h*}` used by Algorithm 1.
Returns `nothing` if infeasible.
"""
function whom(model::CausalModel, goal::Goal; monotone::Bool=false)
	h = lifted_action_search(model, goal; monotone=monotone)
	return h === nothing ? nothing : realise(model, h)
end

"""
	cost_minimal(model, goal, costs; monotone=false)

Answer the cost-minimal query (Problem 3): return a tuple `(A, total_cost)`. In
the single-value case, this is the `n*` cheapest candidates (Corollary
"Cost-Minimality Reduces to Cardinality"). For several action values, it is the
cheapest realisation over all histograms achieving `goal`, i.e., `top_k` with
`k = 1`. Returns `nothing` if infeasible.
"""
function cost_minimal(model::CausalModel, goal::Goal, costs::AbstractVecOrMat;
					  monotone::Bool=false)
	if num_values(model) == 1
		h = lifted_action_search(model, goal; monotone=monotone)
		h === nothing && return nothing
		return first(cheapest_realisations(model, h, costs, 1))
	end
	best = top_k(model, goal, costs, 1; monotone=monotone)
	return best === nothing ? nothing : first(best)
end

"""
	top_k(model, goal, costs, k; monotone=false)

Answer the top-k query (Problem 4): the `k` cheapest distinct action sets
achieving `goal` (Proposition "Cost-Minimal and Top-k Action Sets"), as a vector
of `(A, total_cost)` tuples sorted by increasing cost (fewer than `k` if fewer
action sets achieve `goal`). Unit costs yield the `k` action sets of smallest
cardinality. Returns `nothing` if infeasible.

Every action set realises exactly one histogram, so the result is obtained by
merging the `k` cheapest realisations of each histogram achieving `goal`. The
histograms are visited in non-decreasing action count, and the search stops as
soon as no action set of the current or a larger size can be cheaper than the `k`
sets found so far. This uses at most `binomial(N + m, m)` LiftedCI calls.

If `monotone` is `true` (single action value only, not checked), the feasible
counts `n*, ..., N` are found by binary search, using `O(log N)` LiftedCI calls
instead.
"""
function top_k(model::CausalModel, goal::Goal, costs::AbstractVecOrMat, k::Int;
			   monotone::Bool=false)
	@assert k >= 1 "k must be positive"
	N, m = num_candidates(model), num_values(model)
	C = cost_matrix(model, costs)
	cmin = 0
	if monotone
		h = lifted_action_search(model, goal; monotone=true)
		h === nothing && return nothing
		cmin = sum(h)
	end

	# bound[c + 1]: lower bound on the cost of any action set with c actions (the
	# c smallest costs when each individual receives its cheapest value).
	bound = vcat(0.0, cumsum(sort(vec(minimum(C, dims=2)))))
	results = Tuple{Dict{Int, Any}, Float64}[]
	for c in cmin:N
		length(results) == k && last(results)[2] <= bound[c + 1] && break
		for h in histograms(c, m)
			monotone || achieved(goal, evaluate(model, h)) || continue
			append!(results, cheapest_realisations(model, h, C, k))
			sort!(results; by=last, alg=MergeSort)   # stable: ties keep fewer actions first
			length(results) > k && resize!(results, k)
		end
	end
	return isempty(results) ? nothing : results
end

"""
	cost_matrix(model, costs) -> Matrix{Float64}

Validate `costs` and return them as an `N x m` matrix.
"""
function cost_matrix(model::CausalModel, costs::AbstractVecOrMat)::Matrix{Float64}
	C = costs isa AbstractVector ? reshape(collect(Float64, costs), :, 1) : Float64.(costs)
	@assert size(C) == (num_candidates(model), num_values(model)) "need one cost per candidate and action value"
	@assert all(>=(0), C) "costs must be non-negative"
	return C
end

# ---------------------------------------------------------------------------
# Enumerating the cheapest realisations of a histogram (used in the
# proof of Proposition "Cost-Minimal and Top-k Action Sets").
# ---------------------------------------------------------------------------

"""
	cheapest_realisations(model, h, costs, k) -> Vector{Tuple{Dict{Int,Any}, Float64}}

The `k` cheapest distinct action sets realising the value histogram `h`, sorted
by increasing cost (fewer if `h` has fewer realisations). In the single-value
case, this is a best-first search over the cost-sorted candidates; in general, it
is Murty's ranking of the minimum-cost assignments of individuals to value slots.
"""
function cheapest_realisations(model::CausalModel, h::AbstractVector{<:Integer},
							   costs::AbstractVecOrMat, k::Int)
	V = action_values(model)
	C = cost_matrix(model, costs)
	length(V) == 1 && return _topk_single(C[:, 1], h[1], V[1], k)
	return _topk_murty(C, h, V, k)
end

# Single value: the k cheapest size-n subsets by a Dijkstra-style search over the
# cost-sorted candidates; successors increment one occupied rank.
function _topk_single(costs::Vector{Float64}, n::Int, v, k::Int)
	N = length(costs)
	toset(sel) = Dict{Int, Any}(i => v for i in sel)
	n == 0 && return [(toset(Int[]), 0.0)]

	order = sortperm(costs)          # candidate indices sorted by increasing cost
	sc = costs[order]                # sorted costs
	subset_cost(p) = sum(@view sc[p])

	start = collect(1:n)             # positions into the sorted arrays
	frontier = [(subset_cost(start), start)]   # (cost, positions), min-first
	visited = Set{Vector{Int}}([copy(start)])
	results = Tuple{Dict{Int, Any}, Float64}[]

	while !isempty(frontier) && length(results) < k
		i_min = argmin(first.(frontier))
		c, p = frontier[i_min]
		deleteat!(frontier, i_min)
		push!(results, (toset(order[p]), c))   # map positions back to candidates
		for i in 1:n                            # generate successors
			hi = i < n ? p[i + 1] - 1 : N       # keep positions strictly increasing
			if p[i] < hi
				q = copy(p); q[i] += 1
				if !(q in visited)
					push!(visited, q)
					push!(frontier, (subset_cost(q), q))
				end
			end
		end
	end
	return results
end

# Several values: Murty's algorithm over the assignment of each individual to a
# class in 0..m (0 = untreated, j = j-th action value) with h[j] individuals in
# class j. Partitioning on the class of each individual makes all enumerated
# solutions distinct action sets.
function _topk_murty(C::Matrix{Float64}, h::AbstractVector{<:Integer}, V, k::Int)
	N, m = size(C)
	toset(cls) = Dict{Int, Any}(i => V[cls[i]] for i in 1:N if cls[i] != 0)
	cost_of(cls) = sum((C[i, cls[i]] for i in 1:N if cls[i] != 0); init = 0.0)

	# Subproblem: forced[i] is the class of i or -1 (free); forbidden[i] the
	# excluded classes of i. Returns the cheapest admissible class vector or nothing.
	function solve(forced::Vector{Int}, forbidden::Vector{Set{Int}})
		slots = vcat(zeros(Int, N - sum(h)), (fill(j, h[j]) for j in 1:m)...)
		W = fill(Inf, N, N)
		for i in 1:N, (s, j) in enumerate(slots)
			(forced[i] >= 0 && forced[i] != j) && continue
			j in forbidden[i] && continue
			W[i, s] = j == 0 ? 0.0 : C[i, j]
		end
		perm = hungarian(W)
		perm === nothing && return nothing
		return [slots[perm[i]] for i in 1:N]
	end

	root = (fill(-1, N), [Set{Int}() for _ in 1:N])
	best = solve(root...)
	best === nothing && return Tuple{Dict{Int, Any}, Float64}[]
	queue = [(cost_of(best), best, root)]
	results = Tuple{Dict{Int, Any}, Float64}[]
	while !isempty(queue) && length(results) < k
		i_min = argmin(first.(queue))
		c, cls, (forced, forbidden) = queue[i_min]
		deleteat!(queue, i_min)
		push!(results, (toset(cls), c))
		# Partition the remaining solutions of this subproblem: the t-th child
		# agrees with cls on the free individuals before t and differs at t.
		free = [i for i in 1:N if forced[i] < 0]
		f2, fb2 = copy(forced), deepcopy(forbidden)
		for t in free
			fb = deepcopy(fb2)
			push!(fb[t], cls[t])
			child = solve(f2, fb)
			child === nothing || push!(queue, (cost_of(child), child, (copy(f2), fb)))
			f2[t] = cls[t]
		end
	end
	return results
end

"""
	hungarian(W) -> Union{Vector{Int}, Nothing}

Minimum-cost perfect matching of rows to columns of the square matrix `W`
(`Inf` marks forbidden pairs), via the O(n^3) Hungarian algorithm with
potentials. Returns `perm` with row `i` matched to column `perm[i]`, or `nothing`
if no perfect matching avoids the forbidden pairs.
"""
function hungarian(W::Matrix{Float64})::Union{Vector{Int}, Nothing}
	n = size(W, 1)
	n == 0 && return Int[]
	finite = filter(isfinite, W)
	big = 1.0 + n * (isempty(finite) ? 1.0 : maximum(abs, finite) + 1.0)
	A = [isfinite(x) ? x : big for x in W]
	u, v = zeros(n + 1), zeros(n + 1)
	p, way = zeros(Int, n + 1), zeros(Int, n + 1)   # p[j]: row matched to column j
	for i in 1:n
		p[n + 1] = i
		j0 = n + 1
		minv = fill(Inf, n + 1)
		used = falses(n + 1)
		while p[j0] != 0
			used[j0] = true
			i0, delta, j1 = p[j0], Inf, 0
			for j in 1:n
				used[j] && continue
				cur = A[i0, j] - u[i0] - v[j]
				if cur < minv[j]
					minv[j] = cur
					way[j] = j0
				end
				if minv[j] < delta
					delta = minv[j]
					j1 = j
				end
			end
			for j in 1:n + 1
				if used[j]
					u[p[j]] += delta
					v[j] -= delta
				else
					minv[j] -= delta
				end
			end
			j0 = j1
		end
		while j0 != n + 1
			j1 = way[j0]
			p[j0] = p[j1]
			j0 = j1
		end
	end
	perm = zeros(Int, n)
	for j in 1:n
		perm[p[j]] = j
	end
	any(i -> !isfinite(W[i, perm[i]]), 1:n) && return nothing
	return perm
end
