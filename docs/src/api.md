# API

The docstrings of the exported names and of the operator `div` (a method of `Base.div`), followed by those of the
documented internals.

## Exported

```@autodocs
Modules = [MicroFE]
Private = false
```

```@docs
Base.div(::Any)
```

## Internals

```@autodocs
Modules = [MicroFE]
Public = false
Filter = t -> t !== div
```
