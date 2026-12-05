import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.optimize import linear_sum_assignment

# --- 3B HAVA SAHASI SINIRLARI (metre) ---
BOUNDS = (0.0, 100.0)   # X ve Y ekseni: 0 - 100 m
Z_BOUNDS = (0.0, 60.0)  # Z (İrtifa): 0 - 60 m
DT = 0.05               # Zaman adımı (sn)


# --- 1. 3B İHA MODELİ ---
class UAV3D:
    def __init__(self, uav_id: int, x: float, y: float, z: float):
        self.id = uav_id
        self.pos = np.array([x, y, z], dtype=float)
        self.vel = np.array([0.0, 0.0, 0.0], dtype=float)

        self.max_speed = 18.0   # m/s
        self.max_force = 35.0   # m/s^2
        self.radius = 1.5       # m

        self.state = "ACTIVE"   # ACTIVE veya FAILED
        self.target = None
        self.battery = 100.0
        self.trail = [self.pos.copy()]

    def update(self, force: np.ndarray, dt: float):
        if self.state == "FAILED":
            # Arızalanan İHA yavaşlayıp yere doğru süzülür
            self.vel *= 0.90
            self.vel[2] -= 4.0 * dt
            self.pos += self.vel * dt
            if self.pos[2] < 0.0:
                self.pos[2] = 0.0
                self.vel[:] = 0.0
            return

        # İvme sınırlama
        f_mag = np.linalg.norm(force)
        if f_mag > self.max_force:
            force = (force / f_mag) * self.max_force

        # Hız güncelleme ve sınırlama
        self.vel += force * dt
        speed = np.linalg.norm(self.vel)
        if speed > self.max_speed:
            self.vel = (self.vel / speed) * self.max_speed

        # Konum güncelleme
        self.pos += self.vel * dt
        self.pos[2] = max(0.5, self.pos[2])  # Yer altına girmeyi engelle

        # Batarya tüketimi
        self.battery = max(0.0, self.battery - (0.02 + 0.002 * speed) * dt)
        if self.battery <= 0.0:
            self.state = "FAILED"
            self.target = None

        # 3B uçuş izi (son 35 nokta)
        self.trail.append(self.pos.copy())
        if len(self.trail) > 35:
            self.trail.pop(0)


# --- 2. 3B YAPAY POTANSİYEL ALAN (APF) ---
def compute_apf_force_3d(uav, all_uavs, obstacles):
    total_force = np.zeros(3, dtype=float)

    # A) Hedefe 3B Çekim Kuvveti
    if uav.target is not None:
        to_target = uav.target - uav.pos
        dist = np.linalg.norm(to_target)
        if dist > 1.0:
            desired_speed = min(uav.max_speed, dist * 2.0)
            desired_vel = (to_target / dist) * desired_speed
            total_force += (desired_vel - uav.vel) * 2.5
        else:
            total_force += -uav.vel * 4.0
    else:
        total_force += -uav.vel * 2.0

    # B) Diğer İHA'lardan 3B Küresel İtme Kuvveti
    safe_uav_dist = 12.0
    k_rep_uav = 1500.0
    for other in all_uavs:
        if other.id == uav.id or other.state == "FAILED":
            continue
        diff = uav.pos - other.pos
        dist = np.linalg.norm(diff)
        if 0.05 < dist < safe_uav_dist:
            rep = k_rep_uav * (1.0 / dist - 1.0 / safe_uav_dist) / (dist ** 2)
            total_force += (diff / dist) * min(rep, 80.0)

    # C) 3B Küresel Engellerden (No-Fly Zone) İtme Kuvveti
    obs_margin = 10.0
    k_rep_obs = 3500.0
    for obs in obstacles:
        diff = uav.pos - obs["pos"]
        center_dist = np.linalg.norm(diff)
        dist = center_dist - obs["radius"]
        if 0.05 < dist < obs_margin:
            rep = k_rep_obs * (1.0 / dist - 1.0 / obs_margin) / (dist ** 2)
            total_force += (diff / center_dist) * min(rep, 120.0)

    # D) Zemin (z=0) ve Tavan (z=60) İrtifa Koruması
    if uav.pos[2] < 6.0:
        total_force[2] += (6.0 - uav.pos[2]) * 12.0
    elif uav.pos[2] > Z_BOUNDS[1] - 5.0:
        total_force[2] -= (uav.pos[2] - (Z_BOUNDS[1] - 5.0)) * 12.0

    return total_force


# --- 3. 3B GÖREV DAĞITIMI (HUNGARIAN vs GREEDY) ---
def allocate_tasks_3d(uavs, targets, method="HUNGARIAN"):
    active_uavs = [u for u in uavs if u.state == "ACTIVE"]
    for u in uavs:
        u.target = None

    if not active_uavs or not targets:
        return 0.0

    total_cost = 0.0
    if method == "HUNGARIAN":
        cost_matrix = np.zeros((len(active_uavs), len(targets)))
        for i, u in enumerate(active_uavs):
            for j, t in enumerate(targets):
                cost_matrix[i, j] = np.linalg.norm(u.pos - t)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for r, c in zip(row_ind, col_ind):
            active_uavs[r].target = targets[c]
            total_cost += cost_matrix[r, c]
    else:
        pairs = []
        for u in active_uavs:
            for t_idx, t in enumerate(targets):
                pairs.append((np.linalg.norm(u.pos - t), u, t_idx))
        pairs.sort(key=lambda x: x[0])

        assigned_uavs, assigned_targets = set(), set()
        for dist, u, t_idx in pairs:
            if u.id not in assigned_uavs and t_idx not in assigned_targets:
                u.target = targets[t_idx]
                assigned_uavs.add(u.id)
                assigned_targets.add(t_idx)
                total_cost += dist

    return total_cost


# --- 4. TELEMETRİ METRİKLERİ ---
def compute_metrics_3d(uavs):
    active = [u for u in uavs if u.state == "ACTIVE"]
    min_sep = float("inf")
    collisions = 0
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            d = np.linalg.norm(active[i].pos - active[j].pos)
            if d < min_sep:
                min_sep = d
            if d < (active[i].radius + active[j].radius):
                collisions += 1
    return (min_sep if min_sep != float("inf") else 0.0), collisions


# --- 5. KÜRE ENGEL ÇİZİM YARDIMCISI ---
def draw_sphere(ax, center, radius):
    u = np.linspace(0, 2 * np.pi, 18)
    v = np.linspace(0, np.pi, 12)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones(np.size(u)), np.cos(v))
    return ax.plot_wireframe(x, y, z, color="#ff5555", alpha=0.25, linewidth=0.7)


# --- 6. ANA SİMÜLASYON ---
class SwarmSim3D:
    def __init__(self):
        self.method = "HUNGARIAN"
        self.total_collisions = 0
        self.obs_artists = []

        # Karanlık havacılık teması
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(11, 7.5))
        self.fig.canvas.manager.set_window_title("3D UAV Swarm Simulator (APF + Hungarian)")
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.setup_axes()

        self.reset_scenario()
        self.init_artists()

        # Klavye olaylarını bağla
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def setup_axes(self):
        self.ax.set_facecolor("#0d1117")
        self.fig.patch.set_facecolor("#0d1117")
        self.ax.set_xlim(BOUNDS)
        self.ax.set_ylim(BOUNDS)
        self.ax.set_zlim(Z_BOUNDS)
        self.ax.set_xlabel("X (m)", color="#8b949e")
        self.ax.set_ylabel("Y (m)", color="#8b949e")
        self.ax.set_zlabel("Irtifa Z (m)", color="#8b949e")
        self.ax.view_init(elev=25, azim=-55)

    def reset_scenario(self):
        self.total_collisions = 0
        # 8 İHA başlangıç düzeni (farklı irtifalarda)
        self.uavs = [
            UAV3D(i, 10.0, 12.0 + i * 11.0, 10.0 + (i % 3) * 10.0)
            for i in range(8)
        ]
        # 6 adet 3B hedef
        self.targets = [
            np.array([88.0, 15.0, 45.0]),
            np.array([88.0, 35.0, 20.0]),
            np.array([88.0, 55.0, 50.0]),
            np.array([88.0, 75.0, 25.0]),
            np.array([88.0, 90.0, 40.0]),
            np.array([72.0, 50.0, 15.0]),
        ]
        # 3B Yasaklı Hava Sahaları (Küre engeller)
        self.obstacles = [
            {"pos": np.array([48.0, 35.0, 28.0]), "radius": 11.0},
            {"pos": np.array([55.0, 72.0, 35.0]), "radius": 12.0},
        ]
        self.total_cost = allocate_tasks_3d(self.uavs, self.targets, self.method)

        # Eski engel çizimlerini temizle ve yenilerini çiz
        for art in self.obs_artists:
            art.remove()
        self.obs_artists = [draw_sphere(self.ax, o["pos"], o["radius"]) for o in self.obstacles]

    def init_artists(self):
        self.uav_dots = []
        self.uav_trails = []
        self.uav_links = []

        for _ in self.uavs:
            dot, = self.ax.plot([], [], [], marker="o", markersize=7, color="#00d2ff", linestyle="None")
            trail, = self.ax.plot([], [], [], color="#00d2ff", alpha=0.45, linewidth=1.2)
            link, = self.ax.plot([], [], [], color="#3fb950", alpha=0.35, linestyle="--", linewidth=0.9)
            self.uav_dots.append(dot)
            self.uav_trails.append(trail)
            self.uav_links.append(link)

        self.target_plot, = self.ax.plot([], [], [], marker="^", markersize=8, color="#3fb950", linestyle="None")
        self.hud = self.ax.text2D(0.02, 0.96, "", transform=self.ax.transAxes,
                                  color="#e6edf3", fontsize=10, family="monospace")
        self.controls_hud = self.ax.text2D(
            0.02, 0.92,
            "[X]: Ariza Ver | [N]: Yeni 3B Hedef | [B]: Yeni 3B Engel | [M]: Hungarian/Greedy | [SPACE]: Sifirla",
            transform=self.ax.transAxes, color="#8b949e", fontsize=9, family="monospace"
        )

    def on_key(self, event):
        if event.key == " ":
            self.reset_scenario()
        elif event.key == "m":
            self.method = "GREEDY" if self.method == "HUNGARIAN" else "HUNGARIAN"
            self.total_cost = allocate_tasks_3d(self.uavs, self.targets, self.method)
        elif event.key == "x":
            # Aktif İHA'lardan birini rastgele arızalandır
            active = [u for u in self.uavs if u.state == "ACTIVE"]
            if active:
                victim = active[np.random.randint(len(active))]
                victim.state = "FAILED"
                self.total_cost = allocate_tasks_3d(self.uavs, self.targets, self.method)
        elif event.key == "n":
            # Haritada rastgele 3B hedef ekle
            new_t = np.array([
                np.random.uniform(25.0, 92.0),
                np.random.uniform(10.0, 90.0),
                np.random.uniform(10.0, 52.0),
            ])
            self.targets.append(new_t)
            self.total_cost = allocate_tasks_3d(self.uavs, self.targets, self.method)
        elif event.key == "b":
            # Haritada rastgele 3B küresel engel ekle
            new_obs = {
                "pos": np.array([
                    np.random.uniform(30.0, 75.0),
                    np.random.uniform(20.0, 80.0),
                    np.random.uniform(15.0, 45.0),
                ]),
                "radius": 9.0
            }
            self.obstacles.append(new_obs)
            self.obs_artists.append(draw_sphere(self.ax, new_obs["pos"], new_obs["radius"]))

    def step(self, frame):
        forces = [compute_apf_force_3d(u, self.uavs, self.obstacles) for u in self.uavs]
        for u, f in zip(self.uavs, forces):
            u.update(f, DT)

        min_sep, step_col = compute_metrics_3d(self.uavs)
        self.total_collisions += step_col

        # Hedefleri güncelle
        if self.targets:
            t_arr = np.array(self.targets)
            self.target_plot.set_data_3d(t_arr[:, 0], t_arr[:, 1], t_arr[:, 2])

        # İHA'ları, izlerini ve hedef çizgilerini güncelle
        for i, u in enumerate(self.uavs):
            color = "#00d2ff" if u.state == "ACTIVE" else "#f85149"
            self.uav_dots[i].set_color(color)
            self.uav_dots[i].set_data_3d([u.pos[0]], [u.pos[1]], [u.pos[2]])

            tr = np.array(u.trail)
            self.uav_trails[i].set_color(color)
            self.uav_trails[i].set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])

            if u.target is not None and u.state == "ACTIVE":
                self.uav_links[i].set_data_3d(
                    [u.pos[0], u.target[0]],
                    [u.pos[1], u.target[1]],
                    [u.pos[2], u.target[2]],
                )
            else:
                self.uav_links[i].set_data_3d([], [], [])

        active_cnt = sum(1 for u in self.uavs if u.state == "ACTIVE")
        self.hud.set_text(
            f"Algoritma: {self.method} | Aktif: {active_cnt}/{len(self.uavs)} | "
            f"Maliyet: {self.total_cost:.1f}m | Min Mesafe: {min_sep:.1f}m | Carpisma: {self.total_collisions}"
        )
        return self.uav_dots + self.uav_trails + self.uav_links + [self.target_plot, self.hud]

    def run(self):
        self.ani = FuncAnimation(self.fig, self.step, interval=35, blit=False, cache_frame_data=False)
        plt.show()


if __name__ == "__main__":
    sim = SwarmSim3D()
    sim.run()