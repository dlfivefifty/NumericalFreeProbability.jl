using NumericalFreeProbability, ClassicalOrthogonalPolynomials
using CairoMakie


## Marchenko-Pastur distribution
m,n = 400, 2000
X = randn(m,n)
A = X*X'/n
λ = m/n; a,b = (1-√λ)^2, (1+√λ)^2
mp = ChebyshevUMeasure(a, b, x -> (b-a)/(4π*λ*x))
@test sum(mp)  ≈ 1
# (sqrt.(max.(0, (b .- 𝐱).*(𝐱 .- a))))./(2π*λ*𝐱)
fig = Figure()
ax = Axis(fig[1, 1]; title = "Marchenko–Pastur distribution")
hist!(ax, eigvals(Symmetric(A)); bins=0:0.05:3, normalization=:pdf); fig
𝐱 = range(0,3,100)
lines!(ax, 𝐱, mp[𝐱]; color=:black, alpha=0.8, label=nothing)
fig

cauchytransform(10, mp)
sum(mp[x] / (10-x) for x in a..b)






## Point distribution

fig = Figure()
ax = Axis(fig[1, 1]; title = "Discrete sample")
pm = PointMeasure([-2,-1,1], [1/2, 1/4, 1/4])
hist!(ax, sample(pm,100); bins=-2:0.1:3, normalization=:probability); fig


## Free addition
μ = freeaddition(mp, pm)
fig = Figure()
ax = Axis(fig[1, 1]; title = "Free addition")
hist!(ax, eigvals(Symmetric(A + Diagonal(sample(pm,m)))); bins=-2:0.1:3, normalization=:pdf);fig
𝐱 = range(-2,3,1000)
lines!(ax, 𝐱, μ[𝐱]; color=:black, alpha=0.8, label=nothing); fig



### plots

# f = z -> cauchytransform(z, pm)
# phaseplot(-3..2, -2..2, f)

# R = z -> invcauchytransform(z, pm)



using ComplexPhasePortrait #, Plots


R_mp = function(z)
    c = invcauchytransform(z, mp)
    isempty(c) || isnan(c[1]) ? 0.0 + im*0.0 : c[1] - 1/z
end


R_pm = function(k, z)
    c =  sort(invcauchytransform(z, pm); lt = (a,b) -> abs(a) > abs(b))
    length(c) < k || isnan(c[k]) ? 0.0 + im*0.0 : c[k] - 1/z
end

R_μ  = function(k, z)
    c =  sort(invcauchytransform(z, μ); lt = (a,b) -> abs(a) > abs(b))
    length(c) < k || isnan(c[k]) ? 0.0 + im*0.0 : c[k] - 1/z
end


nx = 300
x = range(-4.2, 1.6, nx)
y = range(-3, 3, nx)
Z = x' .+ reverse(y)*im
M_mp = R_mp.(Z)
contourf(x[1]..x[end], y[1]..y[end], transpose(real.(M_mp)))

img = portrait(M, PTcgrid)
img = map(p -> isnan(p) ? eltype(img)(1.0,1.0,1.0) : p, img)
image(x[1]..x[end], y[1]..y[end], img; interpolate = false)
# phaseplot(x[1]..x[end], y[1]..y[end], R, PTcgrid)



nx = 300
x = range(-2.5, 2.5, nx)
y = range(-2.5, 2.5, nx)
Z = x' .+ reverse(y)*im
M_pm1 = R_pm.(1,Z)
contourf(x[1]..x[end], y[1]..y[end], real.(M_pm1))

img = portrait(M_pm1, PTcgrid)
img = map(p -> isnan(p) ? eltype(img)(1.0,1.0,1.0) : p, img)
image(x[1]..x[end], y[1]..y[end], img; interpolate = false)

M_pm2 = R_pm.(2,Z)
contourf(x[1]..x[end], y[1]..y[end], transpose(real.(M_pm2)))

img = portrait(M_pm2, PTcgrid)
img = map(p -> isnan(p) ? eltype(img)(1.0,1.0,1.0) : p, img)
image(x[1]..x[end], y[1]..y[end], img; interpolate = false)

M_pm3 = R_pm.(3,Z)
img = portrait(M_pm3, PTcgrid)
img = map(p -> isnan(p) ? eltype(img)(1.0,1.0,1.0) : p, img)
image(x[1]..x[end], y[1]..y[end], img; interpolate = false)


# phaseplot(x[1]..x[end], y[1]..y[end], R, PTcgrid)

nx = 300
x = range(-2.5, 2.5, nx)
y = range(-2.5, 2.5, nx)
Z = x' .+ reverse(y)*im
M_mp = R_mp.(Z)
M_μ1 = M_mp + M_pm1
contourf(x[1]..x[end], y[1]..y[end], transpose(real.(M_μ1)))

contourf(x[1]..x[end], y[1]..y[end], transpose(real.(M_pm1)))

M_μ2 = R_μ.(2,Z)
img = portrait(M_μ2, PTcgrid)
img = map(p -> isnan(p) ? eltype(img)(1.0,1.0,1.0) : p, img)
image(x[1]..x[end], y[1]..y[end], img; interpolate = false)

M_μ3 = R_μ.(3,Z)
img = portrait(M_μ3, PTcgrid)
img = map(p -> isnan(p) ? eltype(img)(1.0,1.0,1.0) : p, img)
image(x[1]..x[end], y[1]..y[end], img; interpolate = false)

nx = 300
x = range(-2.5, 3, nx)
y = range(-2.5, 2.5, nx)
Z = x' .+ reverse(y)*im
C_μ = cauchytransform.(Z, Ref(μ))

img = portrait(C_μ)
image(x[1]..x[end], y[1]..y[end], transpose(img); interpolate = false)
# contourf(x[1]..x[end], y[1]..y[end], imag.(C_μ)')


G_pm = function(k, z)
    c =  sort(invcauchytransform(z, pm); lt = (a,b) -> abs(a) > abs(b))
    length(c) < k || isnan(c[k]) ? 0.0 + im*0.0 : c[k]
end

nx = 300
x = range(-1, 1, nx)
y = range(-1, 1, nx)
Z = x' .+ reverse(y)*im
G_pm1 = G_pm.(1, Z)

portrait(G_pm1)
portrait(G_pm2)

portrait(G_pm3)

img = portrait(G_pm1, PTcgrid)
img = map(p -> isnan(p) ? eltype(img)(1.0,1.0,1.0) : p, img)
image(x[1]..x[end], y[1]..y[end], transpose(img); interpolate = false)
# phaseplot(x[1]..x[end], y[1]..y[end], R, PTcgrid)


img = portrait(G_pm2, PTcgrid)
img = map(p -> isnan(p) ? eltype(img)(1.0,1.0,1.0) : p, img)
image(x[1]..x[end], y[1]..y[end], transpose(img); interpolate = false)


img = portrait(G_pm3, PTcgrid)
img = map(p -> isnan(p) ? eltype(img)(1.0,1.0,1.0) : p, img)
image(x[1]..x[end], y[1]..y[end], transpose(img); interpolate = false)


contourf(x[1]..x[end], y[1]..y[end], transpose(real.(G_pm1)); levels=[-(2.0).^(7:-1:0); 0; (2.0).^(0:7)])


G_pm2 = G_pm.(2, Z)
contourf(x[1]..x[end], y[1]..y[end], transpose(real.(G_pm2)))


G_pm3 = G_pm.(3, Z)
contourf(x[1]..x[end], y[1]..y[end], transpose(real.(G_pm3)))

x = range(-3,3,100)
plot(x, μ[x])
plot(2x, freeaddition(μ, μ)[2x])


m,n = 400, 2000
X = randn(m,n)
A = X*X'/n
B = Diagonal(sample(pm,m))
C1 = A + B
X = randn(m,n)
A = X*X'/n
Q = qr(randn(m,m)).Q
B = Q*Diagonal(sample(pm,m))*Q'
C2 = A + B

fig = Figure()
ax = Axis(fig[1, 1]; title = "Free addition")
hist!(ax, eigvals(Symmetric(C1+C2)); bins=-3:0.1:4, normalization=:pdf);fig
𝐱 = range(-3,4,1000)
lines!(ax, 𝐱, freeaddition(μ,μ)[𝐱]; color=:black, alpha=0.8, label=nothing); fig
