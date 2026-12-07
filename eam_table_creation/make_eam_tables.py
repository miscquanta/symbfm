"""Build a single-element Finnis--Sinclair EAM table from equation strings.

Pair and density are functions of interatomic distance r (or rij); embedding
is a function of density rho. The legacy zero-distance convention is retained.
The optional cutoff shift subtracts each pair/density function's value at rcut.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile

import sympy as sp
from atsim.potentials import EAMPotential, Potential, writeSetFLFinnisSinclair
from periodictable import elements


def _compile(expression: str, variable: str):
    if not expression or not expression.strip():
        raise ValueError(f"Empty {variable} equation")
    symbol = sp.Symbol(variable)
    aliases = ({"r": symbol, "rij": symbol} if variable == "r" else {"rho": symbol, "ρ": symbol, "rij": symbol})
    allowed = {**aliases, "exp": sp.exp, "sqrt": sp.sqrt, "sin": sp.sin,
               "cos": sp.cos, "log": sp.log, "Abs": sp.Abs, "pi": sp.pi}
    normalized = expression.replace("−", "-").replace("^", "**").replace("math.", "")
    parsed = sp.sympify(normalized, locals=allowed)
    unknown = parsed.free_symbols - {symbol}
    if unknown:
        raise ValueError(f"Unsubstituted symbols in {variable} equation: {sorted(map(str, unknown))}")
    safe_exp = lambda x: math.exp(max(-700.0, min(700.0, x)))
    fn = sp.lambdify(symbol, parsed, modules=[{"exp": safe_exp}, "math"])
    def evaluate(x: float) -> float:
        value = max(-1e300, min(1e300, float(fn(x))))   # cap |value| at 1e300 (r -> 0), as in the published tables
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite {variable} value at {x}: {value}")
        return value
    return evaluate


def create_table(*, element: str, pair: str, density: str, embed: str,
                 rcut: float, output: str | Path, shift_at_rcut: bool = True,
                 nrho: int = 100000, drho: float = 0.01, dr: float = 0.0005) -> Path:
    """Write an EAM/FS table; refuse to overwrite an existing output file.

    `shift_at_rcut=True` (default): pair and density each subtract their value at rcut,
    so both go to zero at the cutoff. False evaluates the supplied equations directly.
    Embedding is never shifted.
    Units should match LAMMPS metal units (eV, Angstrom, and density convention).
    """
    if rcut <= 0 or dr <= 0 or drho <= 0 or nrho < 2:
        raise ValueError("rcut, dr, drho must be positive and nrho >= 2")
    nr = int(math.floor(rcut / dr + 1e-9))   # grid r_i = i*dr, i < nr; same as the published tables
    if nr < 2:
        raise ValueError("rcut / dr is too small")
    atom = elements.symbol(element)
    pair_fn = _compile(pair, "r")
    density_fn = _compile(density, "r")
    embed_fn = _compile(embed, "rho")
    pair_shift = pair_fn(rcut) if shift_at_rcut else 0.0
    density_shift = density_fn(rcut) if shift_at_rcut else 0.0
    def pair_value(r):
        return 0.0 if r == 0 else pair_fn(r) - pair_shift
    def density_value(r):
        return 0.0 if r == 0 else density_fn(r) - density_shift
    potentials = [EAMPotential(element, atom.number, atom.mass, embed_fn,
                               {element: density_value}, latticeConstant=rcut/2,
                               latticeType="fcc")]
    pairs = [Potential(element, element, pair_value)]
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent,
                                     prefix=f".{output.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writeSetFLFinnisSinclair(nrho, drho, nr, dr, potentials, pairs,
                                    out=handle, comments=[element, "", ""])
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    temporary.rename(output)
    return output


def read_equations_file(path) -> dict:
    """Read 'key = value' lines (element, rcut, pair, density, embed) written by write_equations.py."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--element", default=None, help="metal (default: from the equations file, else Ag)")
    parser.add_argument("--equations", type=Path, default=here / "equations.txt",
                        help="equations file from write_equations.py (element, rcut, pair, density, embed); "
                             "used for anything not given as a flag (default: equations.txt in this folder)")
    parser.add_argument("--pair", help="Pair equation as a string in r or rij")
    parser.add_argument("--density", help="Density equation as a string in r or rij")
    parser.add_argument("--embed", help="Embedding equation as a string in rho")
    parser.add_argument("--rcut", type=float)
    parser.add_argument("--config", type=Path, help="Optional JSON with pair,density,embed,rcut")
    parser.add_argument("--shift-at-rcut", action=argparse.BooleanOptionalAction, default=True,
                        help="subtract pair(rcut) and density(rcut) (default); --no-shift-at-rcut to turn off")
    parser.add_argument("--nrho", type=int, default=100000)
    parser.add_argument("--drho", type=float, default=0.01)
    parser.add_argument("--dr", type=float, default=0.0005)
    parser.add_argument("--output", type=Path, help="Default: eam_tables/<element>.eam.fs")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text()) if args.config else {}
    row = read_equations_file(args.equations) if args.equations and args.equations.exists() else {}
    args.element = args.element or row.get("element", "Ag")
    params = {key: getattr(args, key) if getattr(args, key) is not None else config.get(key, row.get(key))
              for key in ("pair", "density", "embed", "rcut")}
    params["rcut"] = float(params["rcut"]) if params["rcut"] is not None else None
    missing = [key for key, value in params.items() if value is None]
    if missing:
        parser.error("Missing " + ", ".join(missing) + "; give flags or --config")
    output = args.output or here / "eam_tables" / f"{args.element}.eam.fs"
    result = create_table(element=args.element, output=output,
                          shift_at_rcut=args.shift_at_rcut, nrho=args.nrho,
                          drho=args.drho, dr=args.dr, **params)
    print(result)


if __name__ == "__main__":
    main()
