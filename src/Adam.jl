include("reversediff.jl")

function update_param!(param::Value, m::AbstractArray, v::AbstractArray, t::Int, ε, β1, β2, δ)
    m .= β1 .* m .+ (1 - β1) .* param.grad
    v .= β2 .* v .+ (1 - β2) .* (param.grad .^ 2)
    m̂ = m ./ (1 - β1^t)
    v̂ = v ./ (1 - β2^t)
    param.data .-= ε .* m̂ ./ (sqrt.(v̂) .+ δ)
    param.grad .= zero(eltype(param.grad))
end
