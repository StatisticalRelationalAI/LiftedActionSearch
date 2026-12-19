# Aggregate results.csv: mean number of LiftedCI calls and mean wall-clock time
# per (m, N, method). Writes results/aggregated.csv for the R plotting script.

using DelimitedFiles
using Statistics
using Printf

const RESULT_DIR = @__DIR__
const IN_FILE    = string(RESULT_DIR, "/results.csv")
const OUT_FILE   = string(RESULT_DIR, "/aggregated.csv")

function prepare()
	data   = readdlm(IN_FILE, ',')
	header = data[1, :]
	rows   = data[2:end, :]
	col(name) = findfirst(==(name), header)
	iv, iN, im, ic, is = col("m"), col("N"), col("method"), col("ncalls"), col("seconds")

	groups = Dict{Tuple{Int,Int,String}, Vector{Tuple{Float64,Float64}}}()
	for r in 1:size(rows, 1)
		key = (Int(rows[r, iv]), Int(rows[r, iN]), String(rows[r, im]))
		push!(get!(groups, key, Tuple{Float64,Float64}[]),
			  (Float64(rows[r, ic]), Float64(rows[r, is])))
	end

	out = Vector{Any}[]
	push!(out, ["m", "N", "method", "mean_ncalls", "mean_seconds", "n_reps"])
	for (key, vals) in sort(collect(groups); by = first)
		m, N, method = key
		calls = mean(first.(vals))
		secs  = mean(last.(vals))
		push!(out, [m, N, method, calls, secs, length(vals)])
	end

	open(OUT_FILE, "w") do io
		writedlm(io, out, ',')
	end
	@printf("Wrote %d aggregated rows to %s\n", length(out) - 1, OUT_FILE)
end

prepare()
