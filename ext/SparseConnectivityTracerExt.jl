module SparseConnectivityTracerExt
using TransformVariables: TransformVariables
using SparseConnectivityTracer: AbstractTracer

# The global tracers carry no primal value, so the branches in the generic methods cannot be
# evaluated; `ifelse` takes the union of both. Local tracers (`Dual`s) are not
# `AbstractTracer`s and use the generic methods.

function TransformVariables._cauchy_cdf(x::AbstractTracer)
    ifelse(x > -1, one(x) / 2 + atan(x) / π, atan(inv(-x)) / π)
end

function TransformVariables._interval(left::T, right::T, x::AbstractTracer,
                                      p::AbstractTracer) where {T}
    ifelse(x < 0, left + (right - left) * p, right - (right - left) * p)
end

end
