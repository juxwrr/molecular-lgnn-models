import sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["DejaVu Serif"]
out = sys.argv[1]
W = 6.5  # text width, in
EQ = {
 1: r"$L = T - V$",
 2: r"$\dfrac{d}{dt}\left(\dfrac{\partial L}{\partial \dot{q}}\right) - \dfrac{\partial L}{\partial q} = 0$",
 3: r"$\ddot{q} = M^{-1}\left(\dfrac{\partial L}{\partial q} - C\,\dot{q}\right),\qquad M = \dfrac{\partial^{2} L}{\partial \dot{q}\,\partial \dot{q}},\qquad C = \dfrac{\partial^{2} L}{\partial \dot{q}\,\partial q}$",
 4: r"$V(q) = \sum_{(i,j)\in\mathcal{B}} \phi_{\mathrm{bond}}(e_{ij}) + \sum_{i}\left[\phi_{\mathrm{atom}}(h_i) + \phi_{\mathrm{sp}}(s_i)\right] + \sum_{(i,j,k)\in\mathcal{A}} \phi_{\mathrm{angle}} + \sum_{(i,j)\in\mathcal{P}} g(d_{ij})\,\phi_{\mathrm{pair}}$",
 5: r"$T(\dot{q}) = \sum_{i} m_{s_i}\left[\frac{1}{2}|\dot{q}_i|^{2} + 0.01\,\sigma_{s_i}^{2}\,\rho(u_i, s_i)\right],\qquad u_i = \dfrac{|\dot{q}_i|^{2}}{\sigma_{s_i}^{2}}$",
 6: r"$M_i = \dfrac{\partial^{2} T}{\partial \dot{q}_i\,\partial \dot{q}_i^{\top}} = m_{s_i}\left[(1 + 0.02\,\rho')\,I + \dfrac{0.04\,\rho''}{\sigma_{s_i}^{2}}\,\dot{q}_i\dot{q}_i^{\top}\right] \succeq m_{s_i} I$",
 7: r"$\ddot{q}_i = \left(M_i + \lambda I\right)^{-1}\left(-\dfrac{\partial V}{\partial q_i}\right)$",
 8: r"$\mathcal{L} = \dfrac{1}{K}\sum_{k=1}^{K} \dfrac{\langle\, |\hat{q}_i(t + k\Delta t) - q_i(t + k\Delta t)|^{2} \,\rangle}{\langle\, |q_i(t) + k\Delta t\,\dot{q}_i(t) - q_i(t + k\Delta t)|^{2} \,\rangle}$",
 9: r"$\dfrac{d}{dt}\dfrac{\partial(\alpha L)}{\partial \dot{q}} - \dfrac{\partial(\alpha L)}{\partial q} = \alpha\left(\dfrac{d}{dt}\dfrac{\partial L}{\partial \dot{q}} - \dfrac{\partial L}{\partial q}\right) = 0$",
 10: r"$\alpha = \dfrac{\hat{m}_{\mathrm{C}}}{12.011\ \mathrm{amu}},\qquad \hat{F}_i = \dfrac{1}{\alpha}\,\dfrac{\partial L}{\partial q_i}$",
}
FS = 11
info = {}
for n, tex in EQ.items():
    fig = plt.figure(figsize=(W, 1))
    t = fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=FS)
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    h = bb.height + 0.12
    assert bb.width < W - 0.9, (n, bb.width)
    plt.close(fig)
    fig = plt.figure(figsize=(W, h))
    fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=FS)
    fig.text(1.0, 0.5, rf"$\mathrm{{({n})}}$", ha="right", va="center", fontsize=FS)
    fig.savefig(f"{out}/eq{n:02d}.png", dpi=300, facecolor="white")
    plt.close(fig)
    info[n] = {"w_pt": W * 72, "h_pt": round(h * 72, 2), "eq_width_in": round(bb.width, 2)}
print(json.dumps(info))
