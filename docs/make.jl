using Documenter
using FiniteTemperatureLanczos

makedocs(
    modules=[FiniteTemperatureLanczos],
    doctest=true,
    sitename="FiniteTemperatureLanczos.jl",
    format=Documenter.HTML(prettyurls=!("local" in ARGS)),
    authors="Kyungmin Lee",
    checkdocs=:all,
    pages = [
        "Home" => "index.md",
        "API" => "api.md",
    ]
  )

if !("local" in ARGS)
    deploydocs(;
        repo="github.com/kyungminlee/FiniteTemperatureLanczos.jl.git",
        devbranch="main",
    )
end
