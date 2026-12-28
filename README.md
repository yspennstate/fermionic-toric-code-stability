# Long-range entanglement of the fermionic toric code at positive temperature is stable under perturbations

Yitzchak Shmalo

## Abstract

The three-dimensional fermionic toric code is a system of qubits whose thermal states at low positive temperature are far from every mixture of states prepared by shallow circuits. We prove that this long-range entanglement survives every weak local perturbation of the Hamiltonian, with a threshold that does not depend on the temperature. On a lattice of side L, the trace distance to mixtures of states of light cone at most L^(3/4) is 1-O(exp(-cL^(3/4))), and it stays positive for light cones up to a small multiple of L. The main step is a Peierls bound for the excitations of the perturbed codes. It compares partition functions with frozen excitations and uses Hölder's inequality in imaginary time. The bound also shows that, for inverse temperatures up to a constant times L, the bosonic and the fermionic toric code in three dimensions keep three classical bits for a time exponential in L under every local Lindblad dynamics that leaves the thermal state invariant.

Paper: [fermionic-toric-code-stability.pdf](fermionic-toric-code-stability.pdf)

DOI: [10.5281/zenodo.25703601](https://doi.org/10.5281/zenodo.25703601)

## Files

- `figs/`: the plots that `fermionic-toric-code-stability.tex` reads, and the sources of the drawings
- `code/lattice.py`: the algebra of the checks on small lattices, with signs
- `code/zhou_form.py`: comparison with the short string operators of Zhou, Cheng, Rakovszky, von Keyserlingk and Ellison
- `code/flux_energy.py`: free energy of flux loops when the charges move as free fermions; writes `flux_energy.json`
- `code/flux_clusters.py`: heat bath simulation of the fluxes in a transverse field; writes `clusters_L_h_beta.json`
- `code/cleaning.py`: the channel that removes small flux loops; writes `cleaning.json`
- `code/figures.py`: writes the plots from the output files

The programs need `numpy` and `scipy`. In the folder `code`:

    python lattice.py
    python zhou_form.py
    python flux_energy.py 8
    python flux_clusters.py 8 0.2 2.5 1500
    python cleaning.py
    python figures.py ../figs

The simulation in the paper uses the fields 0.2 and 0.4 and the inverse temperatures 2.5, 4 and 8. The seeds are fixed in the programs.

To compile the paper, run `tectonic fermionic-toric-code-stability.tex`, or `pdflatex fermionic-toric-code-stability.tex` three times.
