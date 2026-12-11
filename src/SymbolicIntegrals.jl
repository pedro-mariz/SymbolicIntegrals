module SymbolicIntegrals

using Reduce
using Memoize

export orbital_components,
       IntegralCompilerCache,
       build_S_expr, build_T_expr, build_Vn_expr, build_h_expr, build_Vee_expr,
       get_integral_fn, eval_S, eval_T, eval_Vn, eval_h, eval_Vee,
       integral_latex

const ZERO3 = (0.0, 0.0, 0.0)

# Componentes cartesianos (nx, ny, nz) e pesos para orbitais atômicos reais
const orbital_components = Dict{Symbol, Vector{Tuple{NTuple{3,Int}, Int}}}(
    :s          => [((0,0,0),  1)],
    :px         => [((1,0,0),  1)],
    :py         => [((0,1,0),  1)],
    :pz         => [((0,0,1),  1)],
    :dxy        => [((1,1,0),  1)],
    :dxz        => [((1,0,1),  1)],
    :dyz        => [((0,1,1),  1)],
    :dx2_y2     => [((2,0,0),  1), ((0,2,0), -1)],
    :d2z2_x2_y2 => [((0,0,2),  2), ((2,0,0), -1), ((0,2,0), -1)],
)

function _check_atomic_centers(centers...)
    for r in centers
        if any(!iszero, r)
            error("Centros não nulos/moleculares ainda não implementados neste módulo; use centros na origem para o modelo atômico.")
        end
    end
end

# -------------------------------------------------------------------------
# 1. Blocos simbólicos base (nomenclatura αi, αj, αk, αl e Z)
# -------------------------------------------------------------------------

# Momento 1D de gaussiana centrada na origem: ∫ x^n exp(-a x^2) dx
@memoize function _moment_1d(n::Int, sym_a::Symbol)
    n < 0 && return 0
    isodd(n) && return 0
    n == 0 && return rcall(:(sqrt(pi / $sym_a)))
    k = n ÷ 2
    # (2k - 1)!! / (2^k * a^k) * sqrt(pi / a)
    num = prod(1:2:(2k - 1))
    return rcall(:($num / ((2^$k) * ($sym_a^$k)) * sqrt(pi / $sym_a)))
end

# Sobreposição de duas primitivas cartesianas na origem: <x^i1 y^j1 z^k1 | x^i2 y^j2 z^k2>
function _prim_S(A::NTuple{3,Int}, B::NTuple{3,Int}, sa::Symbol, sb::Symbol)
    i1, j1, k1 = A
    i2, j2, k2 = B
    mx = _moment_1d(i1 + i2, :_asum)
    my = _moment_1d(j1 + j2, :_asum)
    mz = _moment_1d(k1 + k2, :_asum)
    raw = rcall(:($mx * $my * $mz))
    return rcall(:($raw where _asum => ($sa + $sb)))
end

# Operador Laplaciano em 1D aplicado a x^n exp(-b x^2):
# d^2/dx^2 [x^n e^{-b x^2}] = [n(n-1) x^{n-2} - 2b(2n+1) x^n + 4b^2 x^{n+2}] e^{-b x^2}
function _lap_1d(i1::Int, i2::Int, b_sym::Symbol)
    m = i1 + i2
    terms = Any[]
    if i2 >= 2
        c1 = i2 * (i2 - 1)
        push!(terms, :($c1 * $(_moment_1d(m - 2, :_asum))))
    end
    c2 = -2 * i2 - 1
    push!(terms, :(2 * $b_sym * ($c2) * $(_moment_1d(m, :_asum))))
    push!(terms, :(4 * ($b_sym^2) * $(_moment_1d(m + 2, :_asum))))
    expr_sum = Expr(:call, :+, terms...)
    return rcall(expr_sum)
end

# Energia cinética -1/2 ∇^2 de duas primitivas cartesianas na origem
# Usa identidade ∇^2 (x^i y^j z^k exp(-a r^2)) com centros na origem
function _prim_T(A::NTuple{3,Int}, B::NTuple{3,Int}, sa::Symbol, sb::Symbol)
    i1, j1, k1 = A
    i2, j2, k2 = B

    mx = _moment_1d(i1 + i2, :_asum)
    my = _moment_1d(j1 + j2, :_asum)
    mz = _moment_1d(k1 + k2, :_asum)

    lx = _lap_1d(i1, i2, sb)
    ly = _lap_1d(j1, j2, sb)
    lz = _lap_1d(k1, k2, sb)

    tx = rcall(:($lx * $my * $mz))
    ty = rcall(:($mx * $ly * $mz))
    tz = rcall(:($mx * $my * $lz))

    raw = rcall(:(-1//2 * ($tx + $ty + $tz)))
    return rcall(:($raw where _asum => ($sa + $sb)))
end

# Atração nuclear -Z / r para primitivas cartesianas centradas no núcleo (origem)
# Em coordenadas esféricas, r^m exp(-p r^2) integrado em todo espaço:
# ∫_0^∞ r^{m+2} exp(-p r^2) dr = 1/2 * p^{-(m+3)/2} * Γ((m+3)/2)
function _prim_Vn(A::NTuple{3,Int}, B::NTuple{3,Int}, sa::Symbol, sb::Symbol)
    i1, j1, k1 = A
    i2, j2, k2 = B
    # Para funções centradas na origem e potencial -Z/r, os termos angulares
    # preservam a paridade: m = i1+i2 + j1+j2 + k1+k2 deve ser par para integral não-nula
    # em todos os eixos cartesianos (caso simplificado atômico na origem).
    m = i1 + i2 + j1 + j2 + k1 + k2
    isodd(m) && return 0

    # Fator angular médio sobre a esfera unitária para x^px y^py z^pz:
    # ∫_{Ω} x^px y^py z^pz dΩ / (4π) = ((px-1)!! (py-1)!! (pz-1)!!) / (m + 1)!!
    function ang_avg(px::Int, py::Int, pz::Int)
        (isodd(px) || isodd(py) || isodd(pz)) && return 0
        num = prod(1:2:max(1, px - 1)) * prod(1:2:max(1, py - 1)) * prod(1:2:max(1, pz - 1))
        den = prod(1:2:(m + 1))
        return num // den
    end

    ang = ang_avg(i1 + i2, j1 + j2, k1 + k2)
    iszero(ang) && return 0

    # ∫_0^∞ 4π r^2 * (-Z / r) * r^m exp(-p r^2) dr = -4π Z ∫_0^∞ r^{m+1} exp(-p r^2) dr
    # ∫_0^∞ r^{2k+1} exp(-p r^2) dr = k! / (2 p^{k+1}), onde 2k + 1 = m + 1 => k = m ÷ 2
    k = m ÷ 2
    rad = rcall(:(-4 * pi * Z * ($(factorial(k)) / (2 * ((_asum)^($(k + 1)))))) where _asum => ($sa + $sb))
    return rcall(:($ang * $rad))
end

# Expansão de McMurchie-Davidson para repulsão eletrônica Vee (centros na origem)
@memoize function _md_f(t::Int, i::Int, j::Int, sym_p::Symbol)
    (t < 0 || t > i + j) && return 0
    (t == 0 && i == 0 && j == 0) && return 1
    i < j && return _md_f(t, j, i, sym_p)
    expr = :((1//2) * $(_md_f(t - 1, i - 1, j, sym_p)) / $sym_p + $(t + 1) * $(_md_f(t + 1, i - 1, j, sym_p)))
    return rcall(expr)
end

@memoize function _md_R(t::Int, u::Int, v::Int, expr_alpha, n::Int=0)
    (t < 0 || u < 0 || v < 0) && return 0
    if t == 0 && u == 0 && v == 0
        # Caso atômico centrado na origem (R_PQ = 0): F_n(0) = 1 / (2n + 1)
        return rcall(:((-2 * ($expr_alpha))^$n * $(1 // (2n + 1))))
    end
    t > 0 && return rcall(:($((t - 1)) * $(_md_R(t - 2, u, v, expr_alpha, n + 1))))
    u > 0 && return rcall(:($((u - 1)) * $(_md_R(t, u - 2, v, expr_alpha, n + 1))))
    v > 0 && return rcall(:($((v - 1)) * $(_md_R(t, u, v - 2, expr_alpha, n + 1))))
end

function _prim_Vee(A::NTuple{3,Int}, B::NTuple{3,Int},
                    C::NTuple{3,Int}, D::NTuple{3,Int},
                    si::Symbol, sj::Symbol, sk::Symbol, sl::Symbol)
    i1, j1, k1 = A
    i2, j2, k2 = B
    i1p, j1p, k1p = C
    i2p, j2p, k2p = D

    # p = αi + αj, q = αk + αl
    p_expr = :($si + $sj)
    q_expr = :($sk + $sl)
    alpha_expr = :(($p_expr) * ($q_expr) / (($p_expr) + ($q_expr)))
    pref_expr = :(2 / (($p_expr) * ($q_expr)) * sqrt(pi^5 / (($p_expr) + ($q_expr))))

    total = 0
    for t1 in 0:(i1 + i1p), t2 in 0:(i2 + i2p),
        u1 in 0:(j1 + j1p), u2 in 0:(j2 + j2p),
        v1 in 0:(k1 + k1p), v2 in 0:(k2 + k2p)

        ft1 = _md_f(t1, i1, i1p, :_p)
        fu1 = _md_f(u1, j1, j1p, :_p)
        fv1 = _md_f(v1, k1, k1p, :_p)

        ft2 = _md_f(t2, i2, i2p, :_q)
        fu2 = _md_f(u2, j2, j2p, :_q)
        fv2 = _md_f(v2, k2, k2p, :_q)

        R_val = _md_R(t1 + t2, u1 + u2, v1 + v2, :_alpha, 0)
        sgn = isodd(t2 + u2 + v2) ? -1 : 1

        term = rcall(:($ft1 * $fu1 * $fv1 * $ft2 * $fu2 * $fv2 * ($sgn) * $R_val))
        total = rcall(:($total + $term))
    end

    full_expr = rcall(:(($pref_expr) * ($total) where {_p => $p_expr, _q => $q_expr, _alpha => $alpha_expr}))
    return full_expr
end

# -------------------------------------------------------------------------
# 2. Combinação de simetrias reais (s, p, d...)
# -------------------------------------------------------------------------

function _combine_2(kind::Symbol, A::Symbol, B::Symbol; Z_sym::Symbol=:Z)
    _check_atomic_centers(ZERO3, ZERO3)
    acc = 0
    for (tA, cA) in orbital_components[A], (tB, cB) in orbital_components[B]
        coeff = cA * cB
        prim = if kind === :S
            _prim_S(tA, tB, :αi, :αj)
        elseif kind === :T
            _prim_T(tA, tB, :αi, :αj)
        elseif kind === :Vn
            _prim_Vn(tA, tB, :αi, :αj)
        else
            error("Tipo de integral 2-índices desconhecido: $kind")
        end
        acc = rcall(:($acc + ($coeff) * ($prim)))
    end
    return rcall(:($acc), :simplify)
end

build_S_expr(A::Symbol, B::Symbol; rA=ZERO3, rB=ZERO3) =
    (_check_atomic_centers(rA, rB); _combine_2(:S, A, B))

build_T_expr(A::Symbol, B::Symbol; rA=ZERO3, rB=ZERO3) =
    (_check_atomic_centers(rA, rB); _combine_2(:T, A, B))

build_Vn_expr(A::Symbol, B::Symbol; rA=ZERO3, rB=ZERO3) =
    (_check_atomic_centers(rA, rB); _combine_2(:Vn, A, B))

function build_h_expr(A::Symbol, B::Symbol; rA=ZERO3, rB=ZERO3)
    _check_atomic_centers(rA, rB)
    t_expr = _combine_2(:T, A, B)
    v_expr = _combine_2(:Vn, A, B)
    return rcall(:(($t_expr) + ($v_expr)), :simplify)
end

function build_Vee_expr(A::Symbol, B::Symbol, C::Symbol, D::Symbol;
                        rA=ZERO3, rB=ZERO3, rC=ZERO3, rD=ZERO3)
    _check_atomic_centers(rA, rB, rC, rD)
    acc = 0
    for (tA, cA) in orbital_components[A],
        (tB, cB) in orbital_components[B],
        (tC, cC) in orbital_components[C],
        (tD, cD) in orbital_components[D]

        coeff = cA * cB * cC * cD
        prim = _prim_Vee(tA, tB, tC, tD, :αi, :αj, :αk, :αl)
        acc = rcall(:($acc + ($coeff) * ($prim)))
    end
    return rcall(:($acc), :simplify)
end

# -------------------------------------------------------------------------
# 3. Conversão para Expr Julia, compilação sob demanda e cache
# -------------------------------------------------------------------------

# Converte saída do Reduce para Expr Julia limpa e tipada genericamente
function _to_julia_expr(sym_expr)::Expr
    ex = Meta.parse(string(sym_expr))
    function walk(node)
        if node === :pi
            return :(T(π))
        elseif node isa Number && !(node isa Bool)
            return :(T($node))
        elseif node isa Expr
            return Expr(node.head, [walk(arg) for arg in node.args]...)
        else
            return node
        end
    end
    return walk(ex)
end

struct IntegralCompilerCache
    fns::Dict{Any, Function}
    exprs::Dict{Any, Any}
end

IntegralCompilerCache() = IntegralCompilerCache(Dict{Any, Function}(), Dict{Any, Any}())

function get_integral_fn(cache::IntegralCompilerCache, key)
    if haskey(cache.fns, key)
        return cache.fns[key]
    end

    kind = key[1]
    if kind === :S
        _, (A, B) = key
        sym_e = build_S_expr(A, B)
        j_e = _to_julia_expr(sym_e)
        fn = @eval function (αi::Real, αj::Real)
            T = float(promote_type(typeof(αi), typeof(αj)))
            αi, αj = T(αi), T(αj)
            return $j_e
        end
    elseif kind === :T
        _, (A, B) = key
        sym_e = build_T_expr(A, B)
        j_e = _to_julia_expr(sym_e)
        fn = @eval function (αi::Real, αj::Real)
            T = float(promote_type(typeof(αi), typeof(αj)))
            αi, αj = T(αi), T(αj)
            return $j_e
        end
    elseif kind === :Vn
        _, (A, B) = key
        sym_e = build_Vn_expr(A, B)
        j_e = _to_julia_expr(sym_e)
        fn = @eval function (αi::Real, αj::Real, Z::Real)
            T = float(promote_type(typeof(αi), typeof(αj), typeof(Z)))
            αi, αj, Z = T(αi), T(αj), T(Z)
            return $j_e
        end
    elseif kind === :h
        _, (A, B) = key
        sym_e = build_h_expr(A, B)
        j_e = _to_julia_expr(sym_e)
        fn = @eval function (αi::Real, αj::Real, Z::Real)
            T = float(promote_type(typeof(αi), typeof(αj), typeof(Z)))
            αi, αj, Z = T(αi), T(αj), T(Z)
            return $j_e
        end
    elseif kind === :Vee
        _, (A, B, C, D) = key
        sym_e = build_Vee_expr(A, B, C, D)
        j_e = _to_julia_expr(sym_e)
        fn = @eval function (αi::Real, αj::Real, αk::Real, αl::Real)
            T = float(promote_type(typeof(αi), typeof(αj), typeof(αk), typeof(αl)))
            αi, αj, αk, αl = T(αi), T(αj), T(αk), T(αl)
            return $j_e
        end
    else
        error("Chave de integral desconhecida: $key")
    end

    cache.exprs[key] = sym_e
    cache.fns[key] = fn
    return fn
end

eval_S(cache::IntegralCompilerCache, A::Symbol, B::Symbol, αi, αj) =
    get_integral_fn(cache, (:S, (A, B)))(αi, αj)

eval_T(cache::IntegralCompilerCache, A::Symbol, B::Symbol, αi, αj) =
    get_integral_fn(cache, (:T, (A, B)))(αi, αj)

eval_Vn(cache::IntegralCompilerCache, A::Symbol, B::Symbol, αi, αj; Z=2.0) =
    get_integral_fn(cache, (:Vn, (A, B)))(αi, αj, Z)

eval_h(cache::IntegralCompilerCache, A::Symbol, B::Symbol, αi, αj; Z=2.0) =
    get_integral_fn(cache, (:h, (A, B)))(αi, αj, Z)

eval_Vee(cache::IntegralCompilerCache, A::Symbol, B::Symbol, C::Symbol, D::Symbol, αi, αj, αk, αl) =
    get_integral_fn(cache, (:Vee, (A, B, C, D)))(αi, αj, αk, αl)

# -------------------------------------------------------------------------
# 4. Exportação LaTeX separada (apenas para visualização / impressão)
# -------------------------------------------------------------------------

function integral_latex(cache::IntegralCompilerCache, key)
    if !haskey(cache.exprs, key)
        get_integral_fn(cache, key)
    end
    return string(rcall(:($(cache.exprs[key])), :latex))
end

end # module