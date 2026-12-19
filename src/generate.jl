# Generate instances for the scalability experiment. Each instance is an
# employee/revenue (PD-)PCFG with N employees and m training levels (action
# values), built deterministically from a seed, together with a goal threshold tau. run_eval.jl rebuilds the model from
# the seed and runs the paper's algorithms on it with the real inference engine.

using Random
using Printf
using DelimitedFiles

const INSTANCE_DIR = string(@__DIR__, "/../instances")
const OUT_FILE     = string(INSTANCE_DIR, "/instances.csv")

# Domain sizes to sweep. The ground baseline is only run up to a cap in
# run_eval.jl (it enumerates (m+1)^N action sets); the lifted search runs on all.
const DOMAIN_SIZES  = [4, 6, 8, 10, 12, 14, 16, 20, 25, 30, 40, 50, 75, 100]
const SEEDS         = 1:5
const ACTION_VALUES = [1, 2]   # m = number of action values (training levels)

function generate()
	isdir(INSTANCE_DIR) || mkpath(INSTANCE_DIR)
	rows = Vector{Any}[]
	push!(rows, ["id", "m", "N", "model_seed", "tau"])
	id = 0
	for m in ACTION_VALUES, N in DOMAIN_SIZES, s in SEEDS
		rng = MersenneTwister(9000 + s)              # tau drawn per seed, shared across N and m
		tau = round(0.80 + 0.15 * rand(rng); digits = 4)
		id += 1
		push!(rows, [id, m, N, s, tau])
	end
	open(OUT_FILE, "w") do io
		writedlm(io, rows, ',')
	end
	@printf("Wrote %d instances to %s\n", id, OUT_FILE)
end

generate()
