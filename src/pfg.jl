# Parametric factor graphs (PFG), parametric causal factor graphs (PCFG), and
# partially directed PCFGs (PD-PCFG): data structures and grounding.
#
# A PRV is a random-variable name together with logical variables (logvars); a
# parfactor associates a potential table with a tuple of PRVs and, for a causal
# model, records which argument is the *child* (effect) of a directed edge
# (`child = 0` marks an undirected edge, i.e., a PD-PCFG).

"""A logical variable with a finite domain of constants (individuals)."""
struct LogVar
	name::String
	domain::Vector{Int}
end

"""A parameterised random variable: a name, its logvars, and its range."""
struct PRV
	name::String
	logvars::Vector{String}
	range::Vector{Any}
end

isparameterless(p::PRV) = isempty(p.logvars)

"""
	Parfactor(prvs, potential, child, counted=false)

A parfactor over `prvs` with a `potential` table (mapping value tuples, in the
order of `prvs`, to non-negative reals). `child` is the index into `prvs` of the
effect variable of a directed edge, or `0` for an undirected edge (PD-PCFG).

If `counted` is `true`, the first PRV `A(E)` appears count-converted, i.e., the
parfactor is `phi(#_E[A(E)], ...)`. Its logvar `E` is then not a logvar of the
parfactor: all groundings of `A(E)` are arguments of the *same* ground factor. In
the potential table, the first entry of a key is a histogram, given as a tuple of
counts in the order of `range(A)`. All other PRVs must be parameterless.
"""
struct Parfactor
	prvs::Vector{PRV}
	potential::Dict{Tuple, Float64}
	child::Int
	counted::Bool
	function Parfactor(prvs, potential, child, counted=false)
		@assert !counted || (length(prvs[1].logvars) == 1 && child != 1 &&
							 all(isparameterless, prvs[2:end])) "unsupported count-converted parfactor"
		new(prvs, potential, child, counted)
	end
end

"""A (partially directed) parametric causal factor graph."""
struct PCFG
	prvs::Vector{PRV}
	parfactors::Vector{Parfactor}
	logvars::Dict{String, LogVar}
end

# A ground random variable is a name together with a tuple of constants.
const GRV = Tuple{String, Tuple}

"""
A ground factor: its scope, its potential table, and its child index. If
`ncounted > 0`, the first `ncounted` variables of the scope are the groundings of a
count-converted PRV, and the table is indexed by their histogram (see `Parfactor`).
"""
struct GroundFactor
	scope::Vector{GRV}
	table::Dict{Tuple, Float64}
	child::Int
	ncounted::Int
end

"""
	histograms(c, m) -> Vector{Vector{Int}}

All histograms `h = (n_1, ..., n_m)` with `sum(h) == c`, i.e., the weak
compositions of `c` into `m` parts, in lexicographically decreasing order.
"""
function histograms(c::Int, m::Int)::Vector{Vector{Int}}
	m == 1 && return [[c]]
	hs = Vector{Int}[]
	for n1 in c:-1:0, rest in histograms(c - n1, m - 1)
		push!(hs, vcat(n1, rest))
	end
	return hs
end

"""Map from PRV name to its range, for looking up ground-variable ranges."""
rangeof(pcfg::PCFG) = Dict(p.name => p.range for p in pcfg.prvs)

"""
	ground(pcfg) -> Vector{GroundFactor}

Ground every parfactor over the joint domain of its logvars, yielding one ground
factor per combination of constants (shared logvars are instantiated jointly). A
count-converted parfactor yields a single ground factor over all groundings of its
counted PRV.
"""
function ground(pcfg::PCFG)::Vector{GroundFactor}
	facts = GroundFactor[]
	for pf in pcfg.parfactors
		if pf.counted
			dom = pcfg.logvars[pf.prvs[1].logvars[1]].domain
			scope = vcat(GRV[(pf.prvs[1].name, (e,)) for e in dom],
						 GRV[(p.name, ()) for p in pf.prvs[2:end]])
			child = pf.child == 0 ? 0 : length(dom) + pf.child - 1
			push!(facts, GroundFactor(scope, pf.potential, child, length(dom)))
			continue
		end
		lvnames = String[]
		for p in pf.prvs, l in p.logvars
			l in lvnames || push!(lvnames, l)
		end
		if isempty(lvnames)
			scope = GRV[(p.name, ()) for p in pf.prvs]
			push!(facts, GroundFactor(scope, pf.potential, pf.child, 0))
		else
			doms = [pcfg.logvars[l].domain for l in lvnames]
			for combo in Iterators.product(doms...)
				assign = Dict(lvnames[i] => combo[i] for i in 1:length(lvnames))
				scope = GRV[(p.name, Tuple(assign[l] for l in p.logvars)) for p in pf.prvs]
				push!(facts, GroundFactor(scope, pf.potential, pf.child, 0))
			end
		end
	end
	return facts
end
