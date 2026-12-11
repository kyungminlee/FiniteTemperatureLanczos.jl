using Documenter
using FiniteTemperatureLanczos

makedocs(
    modules=[FiniteTemperatureLanczos],
    doctest=true,
    sitename="FiniteTemperatureLanczos.jl",
    format=Documenter.HTML(prettyurls=!("local" in ARGS)),
    authors="Kyungmin Lee",
    warnonly=[:missing_docs],
    checkdocs=:all,
    pages = [
        "Home" => "index.md",
        "API" => "api.md",
    ]
  )

deploydocs(;
    repo="github.com/kyungminlee/FiniteTemperatureLanczos.jl.git",
    devbranch="main",
)
