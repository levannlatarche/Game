import pygame
import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

"""
Prototype: Salle 1 (sur 4) - Lure + Entrée secondaire + Verrouillage

Changements demandés:
- Les murs bloquent le joueur ET l'ennemi (collision).
- Si l'ennemi te voit, il te poursuit (déjà le cas) avec ligne de vue bloquée par murs/portes.

Règles:
- 1 salle, 1 ennemi (non armé), 1 objet à récupérer.
- Le joueur n'a pas d'arme.
- L'ennemi tue au corps a corps (contact).
- Objectif: récupérer l'objet puis aller à la zone EXIT (à droite).
- Action pour "arrêter de garder l'objet":
    -> te montrer (il te voit) pour le faire quitter la zone
    -> passer par l'autre entrée
    -> fermer + verrouiller une porte pour l'empêcher de revenir

Contrôles:
- ZQSD / flèches: bouger
- SHIFT: sprint (fait du bruit)
- E: ouvrir/fermer une porte proche (si verrouillée: déverrouille si tu as la clé)
- L: verrouiller/déverrouiller une porte FERMEE (si tu as la clé)
- R: reset
"""

# ------------------- CONFIG -------------------

WIDTH, HEIGHT = 900, 620
FPS = 60

PLAYER_RADIUS = 12
ENEMY_RADIUS = 14

PLAYER_SPEED = 210.0
PLAYER_SPRINT_SPEED = 310.0
PLAYER_MAX_HP = 3

ENEMY_SPEED = 170.0
ENEMY_VISION_RANGE = 260.0
ENEMY_FOV_DEG = 120.0

MELEE_KILL_DIST = 18.0

NOISE_DURATION = 1.2
NOISE_RADIUS = 220.0

INTERACT_RADIUS = 42.0
WALL_THICKNESS = 12

ENEMY_MAX_FORCE      = 900.0
ENEMY_ARRIVE_RADIUS  = 140.0
ENEMY_STOP_RADIUS    = 10.0
ENEMY_TURN_RATE      = 7.0      # rad/s (plus grand = tourne plus vite)
ENEMY_WALL_LOOKAHEAD = 42.0     # longueur des raycasts
ENEMY_WALL_WHISKER_A = 32.0     # angle whiskers (deg)
ENEMY_WALL_AVOID_W   = 1.35     # poids avoidance
ENEMY_STUCK_TIME     = 0.55     # temps sous vitesse seuil -> stuck
ENEMY_STUCK_SPEED    = 12.0     # seuil vitesse
ENEMY_UNSTUCK_PUSH   = 180.0    # force latérale quand stuck


# ------------------- GOAP -------------------

@dataclass(frozen=True)
class GoapAction:
    name: str
    cost: float
    pre: Dict[str, bool]
    eff: Dict[str, bool]

def state_satisfies(state: Dict[str, bool], desired: Dict[str, bool]) -> bool:
    for k, v in desired.items():
        if state.get(k) != v:
            return False
    return True

def apply_effects(state: Dict[str, bool], eff: Dict[str, bool]) -> Dict[str, bool]:
    ns = dict(state)
    ns.update(eff)
    return ns

def serialize_state(state: Dict[str, bool]) -> Tuple[Tuple[str, bool], ...]:
    return tuple(sorted(state.items()))

def goap_plan(start_state: Dict[str, bool], goal: Dict[str, bool], actions: List[GoapAction], max_expansions: int = 800) -> Optional[List[str]]:
    # Dijkstra
    start_key = serialize_state(start_state)
    frontier: List[Tuple[float, Tuple[Tuple[str, bool], ...]]] = [(0.0, start_key)]
    came_from = {start_key: None}
    came_action = {start_key: None}
    cost_so_far = {start_key: 0.0}

    expansions = 0
    while frontier and expansions < max_expansions:
        frontier.sort(key=lambda x: x[0])
        cur_cost, cur_key = frontier.pop(0)
        cur_state = dict(cur_key)

        if state_satisfies(cur_state, goal):
            path: List[str] = []
            ck = cur_key
            while came_from[ck] is not None:
                path.append(came_action[ck])  # type: ignore
                ck = came_from[ck]  # type: ignore
            path.reverse()
            return path

        expansions += 1
        for act in actions:
            if not state_satisfies(cur_state, act.pre):
                continue
            nxt = apply_effects(cur_state, act.eff)
            nk = serialize_state(nxt)
            nc = cur_cost + act.cost
            if nk not in cost_so_far or nc < cost_so_far[nk]:
                cost_so_far[nk] = nc
                came_from[nk] = cur_key
                came_action[nk] = act.name
                frontier.append((nc, nk))
    return None

# ------------------- MAP OBJECTS -------------------

@dataclass
class Door:
    rect: pygame.Rect
    is_open: bool = True
    is_locked: bool = False
    name: str = "door"

    def center(self) -> pygame.Vector2:
        return pygame.Vector2(self.rect.center)

@dataclass
class Noise:
    pos: pygame.Vector2
    timer: float

@dataclass
class Item:
    pos: pygame.Vector2
    taken: bool = False

# ------------------- COLLISION HELPERS -------------------

def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))

def circle_rect_collision(center: pygame.Vector2, radius: float, rect: pygame.Rect) -> bool:
    # Closest point on rect to circle center
    cx = clamp(center.x, rect.left, rect.right)
    cy = clamp(center.y, rect.top, rect.bottom)
    dx = center.x - cx
    dy = center.y - cy
    return (dx * dx + dy * dy) <= (radius * radius)

class Player:
    def __init__(self, pos: pygame.Vector2):
        self.pos = pos
        self.hp = PLAYER_MAX_HP
        self.has_key = True
        self.has_item = False

    def speed(self) -> float:
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]:
            return PLAYER_SPRINT_SPEED
        return PLAYER_SPEED

    def update(self, dt: float, world: "World"):
        if self.hp <= 0:
            return

        keys = pygame.key.get_pressed()
        move = pygame.Vector2(0, 0)
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            move.y -= 1
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            move.y += 1
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            move.x -= 1
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            move.x += 1

        if move.length_squared() > 0:
            move = move.normalize() * self.speed() * dt
            new_pos = self.pos + move

            # collision murs + portes fermées
            if not world.point_blocked(new_pos, PLAYER_RADIUS):
                self.pos = new_pos

        # sprint -> bruit
        if (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) and move.length_squared() > 0:
            world.spawn_noise(self.pos)

    def draw(self, screen: pygame.Surface):
        pygame.draw.circle(screen, (60, 150, 255), self.pos, PLAYER_RADIUS)

def _rot(v: pygame.Vector2, deg: float) -> pygame.Vector2:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return pygame.Vector2(v.x * c - v.y * s, v.x * s + v.y * c)

    # Helper: clamp magnitude
def _clamp_mag(v: pygame.Vector2, max_mag: float) -> pygame.Vector2:
    m2 = v.length_squared()
    if m2 <= max_mag * max_mag:
        return v
    m = math.sqrt(m2)
    return v * (max_mag / (m + 1e-9))

class Enemy:
    def __init__(self, pos: pygame.Vector2, guard_pos: pygame.Vector2):
        self.pos = pos
        self.vel = pygame.Vector2(0, 0)
        self.facing = pygame.Vector2(1, 0)
        # --- PATROL (aller-retour devant la porte) ---
        self.patrol_points: List[pygame.Vector2] = []
        self.patrol_i = 0
        self.patrol_dir = 1

        self.guard_pos = guard_pos.copy()

        self.current_goal: str = "guard_item"
        self.plan: List[str] = []
        self.plan_i = 0

        self.last_seen_player: Optional[pygame.Vector2] = None
        self.last_seen_timer = 0.0

        self.last_heard_noise: Optional[pygame.Vector2] = None
        self.last_noise_timer = 0.0

    def can_see_player(self, world: "World") -> bool:
        p = world.player
        if p.hp <= 0:
            return False

        to_p = p.pos - self.pos
        dist = to_p.length()
        if dist < 1e-6:
            return True
        if dist > ENEMY_VISION_RANGE:
            return False

        # ligne de vue bloquée par murs/portes fermées
        if world.segment_blocked(self.pos, p.pos):
            return False

        facing = self.facing.normalize() if self.facing.length_squared() > 0 else pygame.Vector2(1, 0)
        dir_to = to_p.normalize()
        dot = facing.dot(dir_to)
        half = math.radians(ENEMY_FOV_DEG) / 2.0
        return dot >= math.cos(half)

    def update_memory(self, dt: float):
        self.last_seen_timer = max(0.0, self.last_seen_timer - dt)
        if self.last_seen_timer == 0.0:
            self.last_seen_player = None

        self.last_noise_timer = max(0.0, self.last_noise_timer - dt)
        if self.last_noise_timer == 0.0:
            self.last_heard_noise = None

    def build_state(self, world: "World") -> Dict[str, bool]:
        p_visible = self.can_see_player(world)
        has_last_seen = self.last_seen_player is not None
        heard_noise = self.last_heard_noise is not None
        near_guard = self.pos.distance_to(self.guard_pos) < 35
        player_has_item = world.player.has_item
        return {
            "player_visible": p_visible,
            "has_last_seen": has_last_seen,
            "heard_noise": heard_noise,
            "near_guard": near_guard,
            "player_has_item": player_has_item,
        }

    def choose_goal(self, s: Dict[str, bool]) -> Tuple[str, Dict[str, bool]]:
    # Si le joueur a l'objet, priorité: le rattraper (ici on "symbolise" en forçant la poursuite)
        if s["player_has_item"]:
            return "catch_player", {"has_last_seen": True}

        # Si je vois le joueur, je veux AU MOINS acquérir/maintenir une position connue -> poursuite
        if s["player_visible"]:
            return "chase_player", {"has_last_seen": True}

        # Si bruit, je vais vérifier
        if s["heard_noise"]:
            return "investigate", {"heard_noise": False}

        # Sinon je garde l'objet
        return "guard_item", {"near_guard": True}

    def actions(self) -> List[GoapAction]:
        return [
            GoapAction("run_to_player", 1.0, {"player_visible": True}, {"has_last_seen": True}),
            GoapAction("search_last_seen", 2.0, {"has_last_seen": True}, {"has_last_seen": False}),
            GoapAction("go_noise", 2.1, {"heard_noise": True}, {"heard_noise": False}),
            GoapAction("return_guard", 1.8, {"near_guard": False}, {"near_guard": True}),
        ]

    def replan(self, world: "World"):
        s = self.build_state(world)
        goal_name, goal = self.choose_goal(s)
        should = (goal_name != self.current_goal) or (self.plan_i >= len(self.plan))
        if should:
            plan = goap_plan(s, goal, self.actions())
            self.current_goal = goal_name
            self.plan = plan if plan is not None else []
            self.plan_i = 0

    def move_towards(self, target: pygame.Vector2, dt: float, world: "World"):
        """
        Steering arrive + wall avoidance + anti-stuck.
        Déplace self.pos et met à jour self.vel et self.facing.
        """

        # ---------- 0) setup ----------
        # direction "forward"
        forward = self.vel.normalize() if self.vel.length_squared() > 1e-6 else (
            self.facing.normalize() if self.facing.length_squared() > 1e-6 else pygame.Vector2(1, 0)
        )

        to_t = target - self.pos
        dist = to_t.length()

        # ---------- 1) ARRIVE desired velocity ----------
        if dist < 1e-6:
            desired_vel = pygame.Vector2(0, 0)
        else:
            desired_speed = ENEMY_SPEED
            if dist < ENEMY_ARRIVE_RADIUS:
                desired_speed = ENEMY_SPEED * (dist / ENEMY_ARRIVE_RADIUS)
            if dist < ENEMY_STOP_RADIUS:
                desired_speed = 0.0
            desired_vel = (to_t / dist) * desired_speed

        steer_seek = desired_vel - self.vel

        # ---------- 2) WALL AVOIDANCE (whiskers) ----------
        # On échantillonne 3 rayons: avant, avant-gauche, avant-droite
        whiskers = [
            (forward, 1.0),
            (_rot(forward, +ENEMY_WALL_WHISKER_A).normalize(), 0.9),
            (_rot(forward, -ENEMY_WALL_WHISKER_A).normalize(), 0.9),
        ]

        avoid = pygame.Vector2(0, 0)

        # On teste un point "ahead" (pas besoin d'intersection exacte)
        # Plus le point est proche d'un mur (colliding), plus on repousse dans la direction opposée
        for dirv, w in whiskers:
            ahead = self.pos + dirv * ENEMY_WALL_LOOKAHEAD
            # sample un peu plus loin aussi
            ahead2 = self.pos + dirv * (ENEMY_WALL_LOOKAHEAD * 0.65)

            hit = world.point_blocked(ahead, ENEMY_RADIUS) or world.point_blocked(ahead2, ENEMY_RADIUS)
            if hit:
                # repousse dans la direction inverse du whisker
                avoid += (-dirv) * (ENEMY_MAX_FORCE * 0.9) * w

        # Poids d'avoidance
        steer = steer_seek + avoid * ENEMY_WALL_AVOID_W
        steer = _clamp_mag(steer, ENEMY_MAX_FORCE)

        # ---------- 3) integrate velocity ----------
        self.vel += steer * dt
        # clamp vitesse
        if self.vel.length_squared() > ENEMY_SPEED * ENEMY_SPEED:
            self.vel = self.vel.normalize() * ENEMY_SPEED

        # ---------- 4) Anti-stuck ----------
        # Si tu ne bouges pas vraiment, pousse latéralement (choix gauche/droite selon free space)
        moved = (self.pos - getattr(self, "_last_pos", self.pos)).length()
        self._last_pos = self.pos.copy()

        speed = self.vel.length()
        if speed < ENEMY_STUCK_SPEED and moved < 0.5:
            self._stuck_t = getattr(self, "_stuck_t", 0.0) + dt
        else:
            self._stuck_t = 0.0

        if self._stuck_t > ENEMY_STUCK_TIME:
            # pousse à gauche ou à droite selon la place
            left  = _rot(forward, +90).normalize()
            right = _rot(forward, -90).normalize()

            testL = self.pos + left * 18
            testR = self.pos + right * 18
            push_dir = left if not world.point_blocked(testL, ENEMY_RADIUS) else right

            self.vel += push_dir * (ENEMY_UNSTUCK_PUSH * dt)
            self._stuck_t = 0.0

        # ---------- 5) propose new position + collision handling ----------
        new_pos = self.pos + self.vel * dt

        # Si collision, essaye "slide" séparément sur X et Y (évite arrêt net)
        if world.point_blocked(new_pos, ENEMY_RADIUS):
            # try X
            try_x = pygame.Vector2(new_pos.x, self.pos.y)
            if not world.point_blocked(try_x, ENEMY_RADIUS):
                self.pos = try_x
                self.vel.y *= 0.25
            else:
                # try Y
                try_y = pygame.Vector2(self.pos.x, new_pos.y)
                if not world.point_blocked(try_y, ENEMY_RADIUS):
                    self.pos = try_y
                    self.vel.x *= 0.25
                else:
                    # bloqué net -> freine
                    self.vel *= 0.15
        else:
            self.pos = new_pos

        # ---------- 6) smooth facing ----------
        if self.vel.length_squared() > 1e-4:
            desired_facing = self.vel.normalize()
            alpha = 1.0 - math.exp(-ENEMY_TURN_RATE * dt)
            # lerp + renormalize
            self.facing = (self.facing.lerp(desired_facing, alpha)).normalize()


    def execute_step(self, world: "World", dt: float):
        # perception
        if self.can_see_player(world):
            self.last_seen_player = world.player.pos.copy()
            self.last_seen_timer = 2.4

        # hearing
        npos = world.closest_noise(self.pos)
        if npos is not None:
            self.last_heard_noise = npos.copy()
            self.last_noise_timer = 1.6

        self.replan(world)

        if self.plan_i >= len(self.plan):
            self.move_towards(self.guard_pos, dt, world)
            return

        step = self.plan[self.plan_i]

        if step == "run_to_player":
            if self.can_see_player(world):
                self.move_towards(world.player.pos, dt, world)
                return

            # si je ne le vois plus, j’essaie d’aller à la dernière position connue
            if self.last_seen_player is not None:
                self.move_towards(self.last_seen_player, dt, world)
                # si j'arrive, je passe à "search_last_seen"
                if self.pos.distance_to(self.last_seen_player) < 20:
                    self.plan_i += 1
                return

            # plus rien à poursuivre
            self.plan_i += 1
            return


        if step == "search_last_seen":
            if self.last_seen_player is None:
                self.plan_i += 1
                return
            self.move_towards(self.last_seen_player, dt, world)
            if self.pos.distance_to(self.last_seen_player) < 20:
                self.last_seen_player = None
                self.plan_i += 1
            return

        if step == "go_noise":
            if self.last_heard_noise is None:
                self.plan_i += 1
                return
            self.move_towards(self.last_heard_noise, dt, world)
            if self.pos.distance_to(self.last_heard_noise) < 22:
                world.consume_noise_near(self.last_heard_noise, 60)
                self.last_heard_noise = None
                self.plan_i += 1
            return

        if step == "return_guard":
            self.move_towards(self.guard_pos, dt, world)
            if self.pos.distance_to(self.guard_pos) < 25:
                self.plan_i += 1
            return

        self.plan_i += 1

    def try_melee_kill(self, world: "World"):
        p = world.player
        if p.hp <= 0:
            return
        if self.pos.distance_to(p.pos) <= MELEE_KILL_DIST:
            p.hp = 0

    def patrol_update(self, world: "World", dt: float):
        if not getattr(self, "patrol_points", None):
            return

        # si la cible actuelle est bloquée, on choisit l'autre (si possible)
        target = self.patrol_points[self.patrol_i]
        if world.point_blocked(target, ENEMY_RADIUS):
            other = 1 - self.patrol_i
            if not world.point_blocked(self.patrol_points[other], ENEMY_RADIUS):
                self.patrol_i = other
                target = self.patrol_points[self.patrol_i]
            else:
                return

        dist = self.pos.distance_to(target)

        # Switch si arrivé (seuil assez large pour éviter "arrive" qui n'atteint jamais)
        if dist < max(ENEMY_STOP_RADIUS, 14):
            self.patrol_i = 1 - self.patrol_i
            return

        self.move_towards(target, dt, world)



    def draw(self, screen: pygame.Surface, world: "World"):
        # CHASE = si goal chase/catch OU si le joueur est visible maintenant
        chasing = (self.current_goal in ("chase_player", "catch_player")) or self.can_see_player(world)

        body_col = (255, 70, 70) if chasing else (220, 70, 70)
        pygame.draw.circle(screen, body_col, self.pos, ENEMY_RADIUS)

        # Cone FOV rempli (semi-transparent)
        facing = self.facing.normalize() if self.facing.length_squared() > 0 else pygame.Vector2(1, 0)
        base = math.atan2(facing.y, facing.x)
        half = math.radians(ENEMY_FOV_DEG) / 2.0

        steps = 28
        pts = [(self.pos.x, self.pos.y)]
        for i in range(steps + 1):
            a = base - half + (2 * half) * (i / steps)
            pts.append((self.pos.x + math.cos(a) * ENEMY_VISION_RANGE,
                        self.pos.y + math.sin(a) * ENEMY_VISION_RANGE))

        fov_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        fill = (255, 140, 80, 70) if chasing else (255, 190, 190, 45)
        edge = (255, 140, 80) if chasing else (255, 210, 210)

        pygame.draw.polygon(fov_surf, fill, pts)
        screen.blit(fov_surf, (0, 0))

        # contour + bords du cône
        pygame.draw.lines(screen, edge, False, pts[1:], 2)
        pygame.draw.line(screen, edge, self.pos, pygame.Vector2(pts[1]), 2)
        pygame.draw.line(screen, edge, self.pos, pygame.Vector2(pts[-1]), 2)

        # flèche direction
        tip = self.pos + facing * 22
        pygame.draw.line(screen, (240, 240, 240), self.pos, tip, 2)

        # debug optionnel: ligne vers joueur si visible
        if self.can_see_player(world):
            pygame.draw.line(screen, (255, 255, 255), self.pos, world.player.pos, 1)

class World:
    def __init__(self):
        # Salle principale
        self.room_rect = pygame.Rect(80, 70, WIDTH - 160, HEIGHT - 140)

        # Deux entrées (ouvertures dans le mur)
        self.entrance_left = Door(pygame.Rect(self.room_rect.left - 6, self.room_rect.centery - 44, 12, 88), True, False, "entrance_left")
        self.entrance_right = Door(pygame.Rect(self.room_rect.right - 6, self.room_rect.centery - 44, 12, 88), True, False, "entrance_right")

        # Petite pièce interne ("vault") et porte intérieure
        self.vault_rect = pygame.Rect(self.room_rect.centerx - 150, self.room_rect.top + 80, 300, 150)

        # Porte placée vers le tiers gauche du mur du bas du vault (pas au centre)
        door_w = 12
        door_h = 64
        door_x = self.vault_rect.left + int(self.vault_rect.width * 0.25) - door_w // 2
        door_y = self.vault_rect.bottom - 6  # au niveau du mur bas
        self.inner_door = Door(pygame.Rect(door_x, door_y, door_w, door_h), True, False, "inner_door")

        # Et garde tes doors:
        self.doors = [self.entrance_left, self.entrance_right, self.inner_door]

        # murs (rectangles épais) avec des trous aux portes
        self.walls: List[pygame.Rect] = []
        self._build_walls()

        # entités
        self.player = Player(pygame.Vector2(self.entrance_left.rect.centerx + 50, self.entrance_left.rect.centery))
        guard_pos = pygame.Vector2(self.vault_rect.centerx, self.inner_door.rect.centery + 10)
        self.enemy = Enemy(pygame.Vector2(guard_pos.x, guard_pos.y), guard_pos)

        door_c = pygame.Vector2(self.inner_door.rect.center)

        # On force la patrouille dans le couloir DEVANT la porte (côté salle principale),
        # pas collée au mur du vault
        patrol_y = self.vault_rect.bottom + 40
        patrol_y = min(patrol_y, self.room_rect.bottom - (WALL_THICKNESS + ENEMY_RADIUS + 10))

        # Limites X "safe" pour ne pas toucher les murs verticaux du vault
        min_x = self.vault_rect.left + (WALL_THICKNESS + ENEMY_RADIUS + 12)
        max_x = self.vault_rect.right - (WALL_THICKNESS + ENEMY_RADIUS + 12)

        # Amplitude autour de la porte, puis clamp
        amp = 80
        left_x = max(min_x, door_c.x - amp)
        right_x = min(max_x, door_c.x + amp)

        self.enemy.patrol_points = [
            pygame.Vector2(left_x, patrol_y),
            pygame.Vector2(right_x, patrol_y),
        ]
        self.enemy.patrol_i = 0

        self.item = Item(pygame.Vector2(self.vault_rect.center))
        self.noises: List[Noise] = []

        # sortie (zone dans la porte de droite, côté intérieur)
        self.exit_zone = pygame.Rect(self.entrance_right.rect.x - 70, self.entrance_right.rect.y, 60, self.entrance_right.rect.height)

        self.win = False
        self.lose = False

    def _build_walls(self):
        t = WALL_THICKNESS
        r = self.room_rect

        # Outer walls, with gaps at entrances
        # Top
        self.walls.append(pygame.Rect(r.left, r.top - t, r.width, t))
        # Bottom
        self.walls.append(pygame.Rect(r.left, r.bottom, r.width, t))

        # Left wall split in two segments (gap = entrance_left rect expanded)
        gap = self.entrance_left.rect.inflate(2, 10)
        self.walls.append(pygame.Rect(r.left - t, r.top, t, gap.top - r.top))
        self.walls.append(pygame.Rect(r.left - t, gap.bottom, t, r.bottom - gap.bottom))

        # Right wall split (gap = entrance_right)
        gap2 = self.entrance_right.rect.inflate(2, 10)
        self.walls.append(pygame.Rect(r.right, r.top, t, gap2.top - r.top))
        self.walls.append(pygame.Rect(r.right, gap2.bottom, t, r.bottom - gap2.bottom))

        # Vault walls (a rectangle), with a gap where inner_door is
        v = self.vault_rect
        # Top
        self.walls.append(pygame.Rect(v.left, v.top - t, v.width, t))
        # Left
        self.walls.append(pygame.Rect(v.left - t, v.top, t, v.height))
        # Right
        self.walls.append(pygame.Rect(v.right, v.top, t, v.height))

        # Bottom split into two segments with gap at inner_door
        dgap = self.inner_door.rect.inflate(14, 2)  # un peu plus large que la porte
        self.walls.append(pygame.Rect(v.left, v.bottom, dgap.left - v.left, t))
        self.walls.append(pygame.Rect(dgap.right, v.bottom, v.right - dgap.right, t))

    # --------- collision & LOS ----------

    def point_blocked(self, pos: pygame.Vector2, radius: float) -> bool:
        # Bloqué par murs
        for w in self.walls:
            if circle_rect_collision(pos, radius, w):
                return True
        # Bloqué par portes fermées
        for d in self.doors:
            if not d.is_open:
                if circle_rect_collision(pos, radius, d.rect):
                    return True
        return False

    def segment_blocked(self, a: pygame.Vector2, b: pygame.Vector2) -> bool:
        # Discrétisation pour LOS
        steps = 18
        for i in range(steps + 1):
            t = i / steps
            x = a.x + (b.x - a.x) * t
            y = a.y + (b.y - a.y) * t
            p = pygame.Vector2(x, y)
            for w in self.walls:
                if w.collidepoint(p.x, p.y):
                    return True
            for d in self.doors:
                if not d.is_open and d.rect.collidepoint(p.x, p.y):
                    return True
        return False

    # --------- noise ----------

    def spawn_noise(self, pos: pygame.Vector2):
        self.noises.append(Noise(pos.copy(), NOISE_DURATION))

    def update_noises(self, dt: float):
        for n in self.noises:
            n.timer -= dt
        self.noises = [n for n in self.noises if n.timer > 0]

    def closest_noise(self, pos: pygame.Vector2) -> Optional[pygame.Vector2]:
        best = None
        best_d = 1e9
        for n in self.noises:
            d = pos.distance_to(n.pos)
            if d < best_d and d <= NOISE_RADIUS:
                best = n.pos
                best_d = d
        return best

    def consume_noise_near(self, pos: pygame.Vector2, radius: float):
        self.noises = [n for n in self.noises if n.pos.distance_to(pos) > radius]

    # --------- interactions ----------

    def nearest_door(self, pos: pygame.Vector2) -> Optional[Door]:
        best = None
        best_d = 1e9
        for d in self.doors:
            dd = d.center().distance_to(pos)
            if dd < best_d:
                best = d
                best_d = dd
        if best is not None and best_d <= INTERACT_RADIUS:
            return best
        return None

    def interact_E(self):
        door = self.nearest_door(self.player.pos)
        if door is None:
            return
        if door.is_locked:
            if self.player.has_key:
                door.is_locked = False
                self.spawn_noise(door.center())
            return
        door.is_open = not door.is_open
        self.spawn_noise(door.center())

    def toggle_lock_L(self):
        door = self.nearest_door(self.player.pos)
        if door is None:
            return
        if not self.player.has_key:
            return
        if door.is_open:
            return  # on verrouille seulement porte fermée
        door.is_locked = not door.is_locked
        self.spawn_noise(door.center())

    # --------- item & end ----------

    def try_take_item(self):
        if self.item.taken:
            return
        if self.player.pos.distance_to(self.item.pos) < 22:
            self.item.taken = True
            self.player.has_item = True

    def update_end_conditions(self):
        self.lose = self.player.hp <= 0
        self.win = self.player.has_item and self.exit_zone.collidepoint(self.player.pos.x, self.player.pos.y)

# ------------------- DRAW -------------------

def draw(world: World, screen: pygame.Surface, font: pygame.font.Font, big: pygame.font.Font):
    screen.fill((20, 20, 25))

    # main room (floor)
    pygame.draw.rect(screen, (55, 55, 70), world.room_rect, border_radius=12)
    pygame.draw.rect(screen, (95, 95, 120), world.room_rect, 2, border_radius=12)

    # vault floor
    pygame.draw.rect(screen, (45, 45, 60), world.vault_rect, border_radius=10)
    pygame.draw.rect(screen, (120, 120, 160), world.vault_rect, 2, border_radius=10)

    # walls
    for w in world.walls:
        pygame.draw.rect(screen, (25, 25, 30), w)

    # doors
    def door_color(d: Door):
        if d.is_locked:
            return (170, 70, 180)
        return (160, 160, 160) if d.is_open else (210, 130, 75)

    for d in world.doors:
        pygame.draw.rect(screen, door_color(d), d.rect, border_radius=4)
        pygame.draw.rect(screen, (20, 20, 20), d.rect, 1, border_radius=4)
    d = world.inner_door
    cx, cy = d.rect.center
    # poignée / serrure
    if d.is_locked:
        pygame.draw.circle(screen, (245, 245, 245), (cx + 10, cy), 4)
    else:
        pygame.draw.circle(screen, (30, 30, 30), (cx + 10, cy), 4)
    # cadre
    pygame.draw.rect(screen, (10, 10, 10), d.rect, 2, border_radius=4)

    # noise markers
    for n in world.noises:
        pygame.draw.circle(screen, (140, 190, 255), n.pos, 10, 2)

    # item
    if not world.item.taken:
        pygame.draw.circle(screen, (245, 210, 70), world.item.pos, 9)
        it = font.render("OBJET", True, (20, 20, 20))
        screen.blit(it, (world.item.pos.x + 12, world.item.pos.y - 10))
    else:
        t = font.render("Objet récupéré", True, (235, 235, 235))
        screen.blit(t, (WIDTH - 180, 16))

    # exit zone
    pygame.draw.rect(screen, (40, 170, 70), world.exit_zone, border_radius=8)
    ex = font.render("EXIT", True, (240, 240, 240))
    screen.blit(ex, (world.exit_zone.x + 8, world.exit_zone.y + 8))

    # entities
    world.player.draw(screen)
    world.enemy.draw(screen, world)

    # UI
    lines = [
        "ZQSD/flèches: bouger   SHIFT: sprint (fait du bruit)",
        "E: ouvrir/fermer porte proche (si verrouillée: déverrouille si clé)",
        "L: verrouiller/déverrouiller une porte FERMEE (clé)",
        "Objectif: prendre l'objet puis aller à EXIT (à droite)",
        f"HP: {world.player.hp}/{PLAYER_MAX_HP}   Clé: {'oui' if world.player.has_key else 'non'}",
        f"GOAP ennemi: goal={world.enemy.current_goal} plan={world.enemy.plan[world.enemy.plan_i:]}",
    ]
    y = HEIGHT - 140
    for ln in lines:
        s = font.render(ln, True, (240, 240, 240))
        screen.blit(s, (16, y))
        y += 20

    if world.win:
        t = big.render("VICTOIRE: objet récupéré + sortie (R pour reset)", True, (255, 255, 255))
        screen.blit(t, (WIDTH // 2 - t.get_width() // 2, HEIGHT // 2 - 40))
    if world.lose:
        t = big.render("DEFAITE: tu as été attrapé (R pour reset)", True, (255, 255, 255))
        screen.blit(t, (WIDTH // 2 - t.get_width() // 2, HEIGHT // 2 - 40))

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Salle 1 - murs + GOAP poursuite")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 22)
    big = pygame.font.SysFont(None, 34)

    world = World()
    running = True
    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    world = World()
                if event.key == pygame.K_e and not world.win and not world.lose:
                    world.interact_E()
                if event.key == pygame.K_l and not world.win and not world.lose:
                    world.toggle_lock_L()

        if not world.win and not world.lose:
            world.player.update(dt, world)
            world.update_noises(dt)

            world.enemy.update_memory(dt)
            world.enemy.patrol_update(world, dt)
            world.enemy.try_melee_kill(world)

            world.try_take_item()
            world.update_end_conditions()

        draw(world, screen, font, big)
        pygame.display.flip()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()

