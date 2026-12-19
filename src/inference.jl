# Exact inference on a ground factor graph: variable elimination for marginal and
# interventional (do) queries. Factors are represented as `(scope, table)` pairs,
# where `scope::Vector{GRV}` and `table` maps value tuples (in scope order) to
# non-negative reals. This is the propositional engine that grounds a PCFG in full
# (used by the ground baseline in the paper's scalability experiment).

@isdefined(GRV) || include(string(@__DIR__, "/pfg.jl"))

const WFactor = Tuple{Vector{GRV}, Dict{Tuple, Float64}}

"""Multiply a collection of factors into a single factor over their union scope."""
function multiply(factors)::WFactor
	product::WFactor = (GRV[], Dict{Tuple, Float64}(() => 1.0))
	for f in factors
		product = _join(product, f)
	end
	return product
end

# Product of two factors as a join of their non-zero entries on the shared variables.
function _join(f::WFactor, g::WFactor)::WFactor
	shared = GRV[v for v in g[1] if v in f[1]]
	fpos = [findfirst(==(v), f[1]) for v in shared]
	gpos = [findfirst(==(v), g[1]) for v in shared]
	grest = [i for i in eachindex(g[1]) if !(g[1][i] in shared)]
	index = Dict{Tuple, Vector{Tuple{Tuple, Float64}}}()
	for (key, val) in g[2]
		iszero(val) && continue
		push!(get!(index, Tuple(key[i] for i in gpos), Tuple{Tuple, Float64}[]),
			  (Tuple(key[i] for i in grest), val))
	end
	table = Dict{Tuple, Float64}()
	for (key, val) in f[2]
		for (rest, w) in get(index, Tuple(key[i] for i in fpos), ())
			table[(key..., rest...)] = val * w
		end
	end
	return (vcat(f[1], g[1][grest]), table)
end

"""Sum a variable `v` out of a factor."""
function sumout(factor::WFactor, v::GRV)::WFactor
	scope, table = factor
	i = findfirst(==(v), scope)
	i === nothing && return factor
	newscope = GRV[s for s in scope if s != v]
	newtable = Dict{Tuple, Float64}()
	for (key, val) in table
		newkey = Tuple(key[j] for j in 1:length(scope) if j != i)
		newtable[newkey] = get(newtable, newkey, 0.0) + val
	end
	return (newscope, newtable)
end

"""Restrict a factor by fixing variable `v` to `val` (removing it from the scope)."""
function restrict_factor(factor::WFactor, v::GRV, val)::WFactor
	scope, table = factor
	i = findfirst(==(v), scope)
	i === nothing && return factor
	newscope = GRV[s for s in scope if s != v]
	newtable = Dict{Tuple, Float64}()
	for (key, pv) in table
		key[i] == val || continue
		newtable[Tuple(key[j] for j in 1:length(scope) if j != i)] = pv
	end
	return (newscope, newtable)
end

"""
	ve_query(working, query) -> Dict

Eliminate every variable except `query` from the working factors and return the
normalised distribution of `query` as a `Dict` keyed by 1-tuples `(value,)`.
"""
function ve_query(working::Vector{WFactor}, query::GRV)::Dict{Tuple, Float64}
	elim = setdiff(union(GRV[], (wf[1] for wf in working)...), [query])
	while !isempty(elim)
		# Greedy min-scope ordering: eliminate the variable with the smallest product.
		sizes = [length(union((wf[1] for wf in working if v in wf[1])...)) for v in elim]
		v = popat!(elim, argmin(sizes))
		involved = WFactor[wf for wf in working if v in wf[1]]
		working = WFactor[wf for wf in working if !(v in wf[1])]
		push!(working, sumout(multiply(involved), v))
	end
	final = multiply(working)
	total = sum(values(final[2]))
	return Dict(k => v / total for (k, v) in final[2])
end

"""
	working_factors(f::GroundFactor, id, rng) -> Vector{WFactor}

Represent a ground factor by tables over its variables. A factor with counted
arguments `x_1, ..., x_n` would need a table with exponentially many entries, so it
is encoded by auxiliary counters `K_i` (the histogram of `x_1, ..., x_i`): one
deterministic factor per step from `K_{i-1}` to `K_i`, and the potential table over
`K_n` and the remaining arguments. Summing out the counters gives exactly the
original factor. `id` makes the counter names unique to the factor.
"""
function working_factors(f::GroundFactor, id::Int, rng)::Vector{WFactor}
	f.ncounted == 0 && return WFactor[(copy(f.scope), copy(f.table))]
	vals = rng[f.scope[1][1]]
	counter(i) = ("#count", (id, i))
	wfs = WFactor[]
	for i in 1:f.ncounted
		table = Dict{Tuple, Float64}()
		for h in histograms(i - 1, length(vals)), (j, v) in enumerate(vals)
			next = Tuple(h[l] + (l == j) for l in eachindex(h))
			table[i == 1 ? (v, next) : (Tuple(h), v, next)] = 1.0
		end
		scope = i == 1 ? GRV[f.scope[1], counter(1)] : GRV[counter(i - 1), f.scope[i], counter(i)]
		push!(wfs, (scope, table))
	end
	push!(wfs, (vcat(GRV[counter(f.ncounted)], f.scope[f.ncounted + 1:end]), copy(f.table)))
	return wfs
end

"""
	query_do(pcfg, query, qval, dovars; evidence) -> Float64

Return `P(query = qval | do(dovars), evidence)` by grounding `pcfg`, applying the
do-surgery (removing the child-defining factor of every intervened variable) and
running variable elimination. `dovars`/`evidence` map ground variables to values.

Semantics: the intervention is applied by factor surgery on the factor graph,
i.e., every ground factor whose child is an intervened variable is removed, the
intervened variables are fixed, and the remaining product is renormalised. This
coincides with Pearl's truncated product formula (used in the paper's proofs)
when the factors are locally normalised conditional distributions P(child |
parents) and every variable is the child of at most one ground factor, i.e., when
the ground model is a causal Bayesian network. This holds for the (fully directed)
employee model. Unlike the lifted engine, this function makes no
structural assumptions on the PCFG, but its cost is exponential in the treewidth
of the ground model.
"""
function query_do(pcfg::PCFG, query::GRV, qval, dovars::Dict{GRV, <:Any};
				  evidence::Dict{GRV, <:Any} = Dict{GRV, Any}())::Float64
	facts = ground(pcfg)
	rng = rangeof(pcfg)
	fixed = merge(Dict{GRV, Any}(evidence), Dict{GRV, Any}(dovars))
	working = WFactor[]
	for (id, f) in enumerate(facts)
		# Surgery: drop the factor that defines an intervened variable (its child).
		f.child != 0 && haskey(dovars, f.scope[f.child]) && continue
		append!(working, working_factors(f, id, rng))
	end
	for (v, val) in fixed
		working = WFactor[restrict_factor(wf, v, val) for wf in working]
	end
	dist = ve_query(working, query)
	return get(dist, (qval,), 0.0)
end
