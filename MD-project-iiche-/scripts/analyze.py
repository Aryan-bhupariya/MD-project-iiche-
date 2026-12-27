import numpy as np
import matplotlib.pyplot as plt

# Map each N to your exact filenames
files_linear = {52: "rg2_N52.dat", 106: "rg2_N106.dat", 214: "rg2_N214.dat"}
files_bridge = {52: "rg2_bridge_N52.dat", 106: "rg2_bridge_N106.dat", 214: "rg2_bridge_N214.dat"}
g_theory = 107 / 405  # 0.264198

def load_rg2(filename):
    data = np.loadtxt(filename, comments="#")
    steps, rg2 = data[:, 0], data[:, 1]
    return steps, rg2

def block_average(values, n_blocks=5):
    # Trim any remainder so all 5 blocks have equal length
    n = (len(values) // n_blocks) * n_blocks
    blocks = values[:n].reshape(n_blocks, -1)
    block_means = blocks.mean(axis=1)
    mean = block_means.mean()
    sem = block_means.std(ddof=1) / np.sqrt(n_blocks)
    return mean, sem

Ns = [52, 106, 214]
lin_means, lin_errs = [], []
br_means, br_errs = [], []

print(f"{'N':<6} {'<Rg2>_lin':<18} {'<Rg2>_bridge':<18} {'g_MD':<18} {'g_MD - g_th':<12}")
print("-" * 76)

for N in Ns:
    _, rg2_l = load_rg2(files_linear[N])
    _, rg2_b = load_rg2(files_bridge[N])

    ml, el = block_average(rg2_l, n_blocks=5)
    mb, eb = block_average(rg2_b, n_blocks=5)

    g_md = mb / ml
    g_err = g_md * np.sqrt((eb / mb)**2 + (el / ml)**2)
    diff = g_md - g_theory

    lin_means.append(ml); lin_errs.append(el)
    br_means.append(mb); br_errs.append(eb)

    print(f"{N:<6} {ml:7.3f} +/- {el:<6.3f} {mb:7.3f} +/- {eb:<6.3f} {g_md:6.4f} +/- {g_err:<6.4f} {diff:+8.4f}")

# --- Plot 1: Part 1 Linear Chain Scaling (ln <Rg^2> vs ln N) ---
lnN = np.log(Ns)
lnRg2 = np.log(lin_means)
slope, intercept = np.polyfit(lnN, lnRg2, 1)
nu = slope / 2.0
print(f"\nLinear chain fit: slope (2*nu) = {slope:.4f}  =>  nu = {nu:.4f}")
print("Compare with: Ideal chain nu = 0.500, Self-avoiding chain nu ≈ 0.588")

plt.figure(figsize=(6, 4.5))
plt.errorbar(lnN, lnRg2, yerr=np.array(lin_errs)/np.array(lin_means), fmt='o', capsize=4, label="MD Linear Chain")
x_fit = np.linspace(lnN.min() - 0.1, lnN.max() + 0.1, 100)
plt.plot(x_fit, slope * x_fit + intercept, '--', label=f"Fit: slope = {slope:.3f} (ν = {nu:.3f})")
plt.xlabel(r"$\ln N$")
plt.ylabel(r"$\ln \langle R_g^2 \rangle$")
plt.title("Part 1: Linear Chain Scaling")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("part1_linear_scaling.png", dpi=300)

# --- Plot 2: Rg^2 vs Time (Production Run Check) ---
fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=False)
for ax, N in zip(axes, Ns):
    t_l, rg2_l = load_rg2(files_linear[N])
    t_b, rg2_b = load_rg2(files_bridge[N])
    ax.plot(t_l, rg2_l, alpha=0.7, lw=0.8, label=f"Linear (N={N})")
    ax.plot(t_b, rg2_b, alpha=0.8, lw=0.8, label=f"Bridged Ring (N={N})")
    ax.set_ylabel(r"$R_g^2$")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Timestep")
fig.suptitle(r"$R_g^2$ vs. Timestep (Production Runs)")
plt.tight_layout()
plt.savefig("rg2_vs_time.png", dpi=300)
print("\nSaved: part1_linear_scaling.png and rg2_vs_time.png")