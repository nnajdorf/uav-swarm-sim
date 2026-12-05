import pygame
import numpy as np
from scipy.optimize import linear_sum_assignment

# --- AYARLAR ---
WIDTH, HEIGHT = 1050, 720
FPS = 60

BG_COLOR = (18, 22, 30)
UAV_ACTIVE_COLOR = (0, 210, 255)
UAV_FAILED_COLOR = (230, 60, 60)
TARGET_COLOR = (60, 230, 120)
OBS_COLOR = (120, 130, 150)
WARN_COLOR = (255, 190, 50)
TEXT_COLOR = (220, 225, 235)


# --- 1. İHA MODELİ ---
class UAV:
    def __init__(self, uav_id: int, x: float, y: float):
        self.id = uav_id
        self.pos = np.array([x, y], dtype=float)
        self.vel = np.array([0.0, 0.0], dtype=float)

        self.max_speed = 150.0
        self.max_force = 260.0
        self.radius = 8.0

        self.state = "ACTIVE"
        self.target = None
        self.battery = 100.0
        self.trail = []

    def update(self, force: np.ndarray, dt: float):
        if self.state == "FAILED":
            self.vel *= 0.92
            self.pos += self.vel * dt
            return

        force_mag = np.linalg.norm(force)
        if force_mag > self.max_force:
            force = (force / force_mag) * self.max_force

        self.vel += force * dt
        speed = np.linalg.norm(self.vel)
        if speed > self.max_speed:
            self.vel = (self.vel / speed) * self.max_speed

        self.pos += self.vel * dt

        self.battery = max(0.0, self.battery - (0.01 + 0.0002 * speed) * dt)
        if self.battery <= 0.0:
            self.state = "FAILED"
            self.target = None

        self.trail.append(self.pos.copy())
        if len(self.trail) > 40:
            self.trail.pop(0)


# --- 2. ÇARPIŞMA ÖNLEME (YAPAY POTANSİYEL ALAN) ---
def compute_apf_force(uav, all_uavs, obstacles):
    total_force = np.array([0.0, 0.0], dtype=float)

    # Hedefe çekim kuvveti
    if uav.target is not None:
        to_target = uav.target - uav.pos
        dist = np.linalg.norm(to_target)
        if dist > 5.0:
            desired_speed = min(uav.max_speed, dist * 2.5)
            desired_vel = (to_target / dist) * desired_speed
            total_force += (desired_vel - uav.vel) * 2.5
        else:
            total_force += -uav.vel * 4.0
    else:
        total_force += -uav.vel * 2.0

    # Diğer İHA'lardan itme kuvveti
    safe_uav_dist = 55.0
    k_rep_uav = 180000.0
    for other in all_uavs:
        if other.id == uav.id or other.state == "FAILED":
            continue
        diff = uav.pos - other.pos
        dist = np.linalg.norm(diff)
        if 0.1 < dist < safe_uav_dist:
            rep_mag = k_rep_uav * (1.0 / dist - 1.0 / safe_uav_dist) / (dist ** 2)
            rep_mag = min(rep_mag, 500.0)
            total_force += (diff / dist) * rep_mag

    # Engellerden itme kuvveti
    obs_margin = 45.0
    k_rep_obs = 350000.0
    for obs in obstacles:
        diff = uav.pos - obs["pos"]
        dist = np.linalg.norm(diff) - obs["radius"]
        if 0.1 < dist < obs_margin:
            rep_mag = k_rep_obs * (1.0 / dist - 1.0 / obs_margin) / (dist ** 2)
            rep_mag = min(rep_mag, 700.0)
            total_force += (diff / np.linalg.norm(diff)) * rep_mag

    return total_force


# --- 3. GÖREV DAĞITIMI (HUNGARIAN vs GREEDY) ---
def allocate_tasks(uavs, targets, method="HUNGARIAN"):
    active_uavs = [u for u in uavs if u.state == "ACTIVE"]
    for u in uavs:
        u.target = None

    if not active_uavs or not targets:
        return 0.0

    total_cost = 0.0

    if method == "HUNGARIAN":
        # Maliyet matrisi: satırlar İHA, sütunlar Hedef (Öklid mesafesi)
        cost_matrix = np.zeros((len(active_uavs), len(targets)))
        for i, u in enumerate(active_uavs):
            for j, t in enumerate(targets):
                cost_matrix[i, j] = np.linalg.norm(u.pos - t)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for r, c in zip(row_ind, col_ind):
            active_uavs[r].target = targets[c]
            total_cost += cost_matrix[r, c]

    else:  # GREEDY
        pairs = []
        for u in active_uavs:
            for t_idx, t in enumerate(targets):
                pairs.append((np.linalg.norm(u.pos - t), u, t_idx))
        pairs.sort(key=lambda x: x[0])

        assigned_uavs = set()
        assigned_targets = set()
        for dist, u, t_idx in pairs:
            if u.id not in assigned_uavs and t_idx not in assigned_targets:
                u.target = targets[t_idx]
                assigned_uavs.add(u.id)
                assigned_targets.add(t_idx)
                total_cost += dist

    return total_cost


# --- 4. TELEMETRİ VE GÜVENLİK METRİKLERİ ---
def compute_metrics(uavs):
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


# --- 5. SENARYO VE ANA DÖNGÜ ---
def init_scenario(method="HUNGARIAN"):
    uavs = [UAV(i, 80.0, 90.0 + i * 75.0) for i in range(8)]
    targets = [
        np.array([880.0, 120.0]),
        np.array([880.0, 240.0]),
        np.array([880.0, 360.0]),
        np.array([880.0, 480.0]),
        np.array([880.0, 580.0]),
        np.array([700.0, 350.0]),
    ]
    obstacles = [
        {"pos": np.array([420.0, 250.0]), "radius": 55.0},
        {"pos": np.array([520.0, 480.0]), "radius": 65.0},
    ]
    cost = allocate_tasks(uavs, targets, method)
    return uavs, targets, obstacles, cost


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("UAV Swarm Simulator - v2 (Hungarian + Telemetry)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 15)

    alloc_method = "HUNGARIAN"
    uavs, targets, obstacles, total_cost = init_scenario(alloc_method)
    total_collisions = 0
    running = True

    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    uavs, targets, obstacles, total_cost = init_scenario(alloc_method)
                    total_collisions = 0

                elif event.key == pygame.K_m:  # Algoritma değiştir
                    alloc_method = "GREEDY" if alloc_method == "HUNGARIAN" else "HUNGARIAN"
                    total_cost = allocate_tasks(uavs, targets, alloc_method)

                elif event.key == pygame.K_o:  # Fare konumuna yeni engel ekle
                    m_pos = np.array(pygame.mouse.get_pos(), dtype=float)
                    obstacles.append({"pos": m_pos, "radius": 45.0})

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = np.array(pygame.mouse.get_pos(), dtype=float)
                if event.button == 1:  # Sol tık: Yeni hedef
                    targets.append(mouse_pos)
                    total_cost = allocate_tasks(uavs, targets, alloc_method)
                elif event.button == 3:  # Sağ tık: Arıza enjeksiyonu
                    for u in uavs:
                        if np.linalg.norm(u.pos - mouse_pos) < 25.0:
                            u.state = "FAILED" if u.state == "ACTIVE" else "ACTIVE"
                            total_cost = allocate_tasks(uavs, targets, alloc_method)
                            break

        forces = [compute_apf_force(u, uavs, obstacles) for u in uavs]
        for u, f in zip(uavs, forces):
            u.update(f, dt)

        min_sep, step_collisions = compute_metrics(uavs)
        total_collisions += step_collisions

        # --- ÇİZİM ---
        screen.fill(BG_COLOR)

        for obs in obstacles:
            pos = obs["pos"].astype(int)
            pygame.draw.circle(screen, (60, 40, 50), pos, int(obs["radius"] + 45), 1)
            pygame.draw.circle(screen, OBS_COLOR, pos, int(obs["radius"]))

        for t in targets:
            pos = t.astype(int)
            pygame.draw.circle(screen, TARGET_COLOR, pos, 7, 2)
            pygame.draw.line(screen, TARGET_COLOR, (pos[0] - 10, pos[1]), (pos[0] + 10, pos[1]), 1)
            pygame.draw.line(screen, TARGET_COLOR, (pos[0], pos[1] - 10), (pos[0], pos[1] + 10), 1)

        for u in uavs:
            color = UAV_ACTIVE_COLOR if u.state == "ACTIVE" else UAV_FAILED_COLOR
            if len(u.trail) > 1:
                pygame.draw.lines(screen, (40, 80, 100), False, [p.astype(int) for p in u.trail], 1)
            if u.target is not None and u.state == "ACTIVE":
                pygame.draw.line(screen, (45, 70, 85), u.pos.astype(int), u.target.astype(int), 1)
            pygame.draw.circle(screen, color, u.pos.astype(int), int(u.radius))
            label = font.render(f"U{u.id} ({int(u.battery)}%)", True, TEXT_COLOR)
            screen.blit(label, (u.pos[0] + 10, u.pos[1] - 10))

        # --- ÜST TELEMETRİ PANELİ (HUD) ---
        active_count = sum(1 for u in uavs if u.state == "ACTIVE")
        sep_color = WARN_COLOR if min_sep < 30.0 else TEXT_COLOR

        hud_line1 = f"Algoritma: {alloc_method} | Aktif: {active_count}/{len(uavs)} | Maliyet: {total_cost:.0f}px | Min Mesafe: {min_sep:.1f}px | Carpisma: {total_collisions}"
        hud_line2 = "[Sol Tik]: Hedef | [Sag Tik]: Ariza | [O]: Engel Ekle | [M]: Hungarian/Greedy | [R]: Sifirla"

        screen.blit(font.render(hud_line1, True, sep_color), (15, 12))
        screen.blit(font.render(hud_line2, True, (150, 160, 175)), (15, 34))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()