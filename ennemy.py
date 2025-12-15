import pygame
import math
import sys

# ---------- CONFIG ----------
WIDTH, HEIGHT = 800, 600
PLAYER_SPEED = 4
ENEMY_SPEED = 2

VISION_RANGE = 250
HEARING_RANGE = 300
FIRE_RANGE = 220

NOISE_DURATION = 2.0        # secondes
UNDER_FIRE_DURATION = 1.5   # secondes
LAST_KNOWN_DURATION = 5.0   # secondes

PLAYER_MAX_HP = 3
ENEMY_MAX_HP = 5

PLAYER_FIRE_COOLDOWN = 5.0  # secondes
ENEMY_FIRE_COOLDOWN = 1.0   # secondes (pour éviter qu'il te spam)

FOV_ANGLE = math.pi / 2.0   # 90° -> quart de cercle
FOV_HALF = FOV_ANGLE / 2.0

STUN_DURATION = 1.2         # secondes de stun après avoir ete touche


# ---------- BT NODE CLASSES ----------

class Node:
    def tick(self, enemy, world):
        raise NotImplementedError


class Selector(Node):
    def __init__(self, *children):
        self.children = children

    def tick(self, enemy, world):
        for child in self.children:
            if child.tick(enemy, world):  # retourne True si succès
                return True
        return False


class Sequence(Node):
    def __init__(self, *children):
        self.children = children

    def tick(self, enemy, world):
        for child in self.children:
            if not child.tick(enemy, world):
                return False
        return True


class Condition(Node):
    def __init__(self, func):
        self.func = func

    def tick(self, enemy, world):
        return self.func(enemy, world)


class Action(Node):
    def __init__(self, func):
        self.func = func

    def tick(self, enemy, world):
        self.func(enemy, world)
        return True


# ---------- GAME OBJECTS ----------

class Player:
    def __init__(self, x, y):
        self.pos = pygame.Vector2(x, y)
        self.hp = PLAYER_MAX_HP
        self.fire_cooldown = 0.0  # temps restant avant prochain tir

    def handle_input(self):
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
            move = move.normalize() * PLAYER_SPEED
        self.pos += move
        self.pos.x = max(0, min(WIDTH, self.pos.x))
        self.pos.y = max(0, min(HEIGHT, self.pos.y))

    def update(self, dt):
        if self.fire_cooldown > 0:
            self.fire_cooldown -= dt
            if self.fire_cooldown < 0:
                self.fire_cooldown = 0

    def draw(self, screen):
        pygame.draw.circle(screen, (50, 150, 255), self.pos, 12)


class Enemy:
    def __init__(self, x, y, patrol_points):
        self.pos = pygame.Vector2(x, y)
        self.patrol_points = [pygame.Vector2(p) for p in patrol_points]
        self.current_patrol_index = 0

        self.facing = pygame.Vector2(-1, 0)  # regarde vers la gauche au début
        self.vel = pygame.Vector2(0, 0)

        # paramètres steering
        self.max_speed = ENEMY_SPEED * 60.0   # pixels/sec (car tu fais dt)
        self.max_force = 900.0                # accel max (à ajuster)
        self.arrive_radius = 80.0

        # Mémoire
        self.last_known_player_pos = None
        self.last_known_timer = 0.0

        self.noise_pos = None
        self.noise_timer = 0.0

        self.under_fire_pos = None
        self.under_fire_timer = 0.0

        # Pour dessiner les tirs
        self.shot_line = None
        self.shot_line_timer = 0.0

        self.fire_cooldown = 0.0

        self.hp = ENEMY_MAX_HP

        # NEW: stun
        self.stun_timer = 0.0

        # BT root
        self.bt_root = None

    def update(self, dt, world):
        # Timers de mémoire / effets visuels
        if self.noise_timer > 0:
            self.noise_timer -= dt
            if self.noise_timer <= 0:
                self.noise_pos = None

        if self.under_fire_timer > 0:
            self.under_fire_timer -= dt
            if self.under_fire_timer <= 0:
                self.under_fire_pos = None

        if self.last_known_timer > 0:
            self.last_known_timer -= dt
            if self.last_known_timer <= 0:
                self.last_known_player_pos = None

        if self.shot_line_timer > 0:
            self.shot_line_timer -= dt
            if self.shot_line_timer <= 0:
                self.shot_line = None

        if self.fire_cooldown > 0:
            self.fire_cooldown -= dt
            if self.fire_cooldown < 0:
                self.fire_cooldown = 0

        # NEW: gestion du stun
        if self.stun_timer > 0:
            self.stun_timer -= dt
            if self.stun_timer < 0:
                self.stun_timer = 0
            # Pendant le stun, il ne bouge pas et ne réfléchit pas
            self.vel *= 0.0
            return

        # Tick de l’arbre de comportement
        if self.bt_root is not None and self.hp > 0:
            self.bt_root.tick(self, world)

    def move_towards(self, target, dt):
        target = pygame.Vector2(target)
        to_target = target - self.pos
        dist = to_target.length()
        if dist < 1e-6:
            return

        desired_dir = to_target / dist

        # ARRIVE: ralentissement à l’approche
        desired_speed = self.max_speed
        if dist < self.arrive_radius:
            desired_speed = self.max_speed * (dist / self.arrive_radius)

        desired_vel = desired_dir * desired_speed

        # steering = desired - current
        steering = desired_vel - self.vel
        if steering.length_squared() > 0:
            steering = steering.normalize() * min(self.max_force, steering.length())

        # intégration
        self.vel += steering * dt

        # clamp vitesse
        v = self.vel.length()
        if v > self.max_speed:
            self.vel = (self.vel / v) * self.max_speed

        # update position
        self.pos += self.vel * dt

        # facing suit la vitesse si possible
        if self.vel.length_squared() > 1e-4:
            self.facing = self.vel.normalize()

        # clamp dans l’écran
        self.pos.x = max(0, min(WIDTH, self.pos.x))
        self.pos.y = max(0, min(HEIGHT, self.pos.y))


    def patrol(self, dt):
        if not self.patrol_points:
            return
        target = self.patrol_points[self.current_patrol_index]
        if self.pos.distance_to(target) < 10:
            self.current_patrol_index = (self.current_patrol_index + 1) % len(self.patrol_points)
        self.move_towards(target, dt)


    def shoot_at(self, target_pos):
        # On dessine une ligne pendant un court laps de temps
        self.shot_line = (self.pos.copy(), pygame.Vector2(target_pos))
        self.shot_line_timer = 0.2

    def try_shoot(self, target_pos, world):
        # Si stun, ne peut pas tirer
        if self.stun_timer > 0:
            return

        # cooldown tir ennemi
        if self.fire_cooldown > 0:
            return

        self.fire_cooldown = ENEMY_FIRE_COOLDOWN

        direction = pygame.Vector2(target_pos) - self.pos
        if direction.length_squared() > 0:
            self.facing = direction.normalize()

        self.shoot_at(target_pos)

        # Vérifier si le joueur est touché (simplement si près de la cible)
        player = world["player"]
        if player.hp > 0 and player.pos.distance_to(target_pos) < 20:
            player.hp -= 1

    def draw_fov(self, screen):
        # Dessine un quart de cercle devant l'ennemi (FOV)
        if self.facing.length_squared() == 0:
            facing = pygame.Vector2(1, 0)
        else:
            facing = self.facing.normalize()

        base_angle = math.atan2(facing.y, facing.x)
        points = [self.pos]
        steps = 20  # plus de steps = plus joli
        for i in range(steps + 1):
            t = -FOV_HALF + (FOV_ANGLE * i / steps)
            angle = base_angle + t
            x = self.pos.x + math.cos(angle) * VISION_RANGE
            y = self.pos.y + math.sin(angle) * VISION_RANGE
            points.append((x, y))

        color = (255, 220, 220)
        # Si stun, FOV un peu plus foncé
        if self.stun_timer > 0:
            color = (200, 150, 150)
        pygame.draw.polygon(screen, color, points, 1)

    def draw(self, screen):
        color = (220, 60, 60)
        if self.stun_timer > 0:
            color = (180, 180, 60)  # couleur différente si stun
        pygame.draw.circle(screen, color, self.pos, 14)

        # Champ de vision (quart de cercle)
        self.draw_fov(screen)

        # Bruit
        if self.noise_pos is not None:
            pygame.draw.circle(screen, (150, 150, 255), self.noise_pos, 8, 2)

        # Position connue du joueur
        if self.last_known_player_pos is not None:
            pygame.draw.circle(screen, (255, 255, 0), self.last_known_player_pos, 6)

        # Tirs
        if self.shot_line is not None:
            start, end = self.shot_line
            pygame.draw.line(screen, (255, 255, 0), start, end, 2)


# ---------- CONDITIONS / ACTIONS POUR LE BT ----------

def can_see_player(enemy, world):
    player = world["player"]
    to_player = player.pos - enemy.pos
    dist = to_player.length()
    if dist == 0 or dist > VISION_RANGE:
        return False

    # Orientation de l'ennemi
    if enemy.facing.length_squared() == 0:
        facing = pygame.Vector2(1, 0)
    else:
        facing = enemy.facing.normalize()

    dir_to_player = to_player.normalize()
    dot = facing.dot(dir_to_player)

    # cos(angle) >= cos(FOV_HALF)  -> angle <= FOV_HALF
    return dot >= math.cos(FOV_HALF)


def is_under_fire(enemy, world):
    return enemy.under_fire_pos is not None


def has_heard_noise(enemy, world):
    return enemy.noise_pos is not None


def knows_last_position(enemy, world):
    return enemy.last_known_player_pos is not None


def not_see_player(enemy, world):
    return not can_see_player(enemy, world)


def action_attack_player(enemy, world):
    player = world["player"]
    enemy.last_known_player_pos = player.pos.copy()
    enemy.last_known_timer = LAST_KNOWN_DURATION
    enemy.try_shoot(player.pos, world)


def action_retaliate(enemy, world):
    if enemy.under_fire_pos is not None:
        enemy.last_known_player_pos = enemy.under_fire_pos.copy()
        enemy.last_known_timer = LAST_KNOWN_DURATION
        enemy.try_shoot(enemy.under_fire_pos, world)


def action_go_to_noise(enemy, world):
    if enemy.noise_pos is not None:
        enemy.move_towards(enemy.noise_pos, world["dt"])

def action_go_to_last_known(enemy, world):
    if enemy.last_known_player_pos is not None:
        enemy.move_towards(enemy.last_known_player_pos, world["dt"])


def action_patrol(enemy, world):
    enemy.patrol(world["dt"])


# ---------- CREATION D'UNE NOUVELLE PARTIE ----------

def create_game_state():
    player = Player(WIDTH / 4, HEIGHT / 2)
    enemy = Enemy(3 * WIDTH / 4, HEIGHT / 2,
                  patrol_points=[(600, 150), (750, 450), (450, 450), (600, 150)])

    # Construction de l’arbre de comportement
    root = Selector(
        # 1) Si voit le joueur : tirer + connaître sa position
        Sequence(
            Condition(can_see_player),
            Action(action_attack_player)
        ),
        # 2) Sinon, si se fait tirer dessus : tirer vers la source + connaître la position
        Sequence(
            Condition(is_under_fire),
            Action(action_retaliate)
        ),
        # 3) Sinon, si entend un bruit : s’y diriger
        Sequence(
            Condition(has_heard_noise),
            Action(action_go_to_noise)
        ),
        # 4) Sinon, si connaît une position mais ne voit pas : s’y diriger
        Sequence(
            Condition(knows_last_position),
            Condition(not_see_player),
            Action(action_go_to_last_known)
        ),
        # 5) Sinon : patrouille
        Action(action_patrol)
    )
    enemy.bt_root = root

    world = {"player": player}
    return player, enemy, world


# ---------- MAIN LOOP ----------

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Behaviour Tree + FOV + HP + Stun")
    clock = pygame.time.Clock()

    player, enemy, world = create_game_state()

    running = True

    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                # NEW: relancer la partie avec R
                if event.key == pygame.K_r:
                    player, enemy, world = create_game_state()
                    continue

                # Tir du joueur avec cooldown 5s
                if event.key == pygame.K_SPACE and player.hp > 0:
                    if player.fire_cooldown <= 0:
                        player.fire_cooldown = PLAYER_FIRE_COOLDOWN
                        # Si l'ennemi est à portée, on le touche
                        if enemy.pos.distance_to(player.pos) <= FIRE_RANGE and enemy.hp > 0:
                            enemy.hp -= 1
                            # L'ennemi sait d'où vient le tir
                            enemy.under_fire_pos = player.pos.copy()
                            enemy.under_fire_timer = UNDER_FIRE_DURATION
                            # NEW: stun de l'ennemi
                            enemy.stun_timer = STUN_DURATION

                # Bruit au niveau du curseur
                if event.key == pygame.K_n:
                    mouse_pos = pygame.mouse.get_pos()
                    mouse_vec = pygame.Vector2(mouse_pos)
                    # L'ennemi entend le bruit seulement si dans sa portée d'écoute
                    if enemy.pos.distance_to(mouse_vec) <= HEARING_RANGE:
                        enemy.noise_pos = mouse_vec
                        enemy.noise_timer = NOISE_DURATION

        # Etats de victoire/defaite
        win = enemy.hp <= 0
        lose = player.hp <= 0

        if player.hp > 0 and not win:
            player.handle_input()

        player.update(dt)
        world["dt"] = dt
        enemy.update(dt, world)

        # Draw
        screen.fill((30, 30, 30))

        # Aides visuelles pour le joueur
        # Zone de tir du joueur
        pygame.draw.circle(screen, (80, 80, 0), player.pos, FIRE_RANGE, 1)
        # Zone d'écoute de l'ennemi
        pygame.draw.circle(screen, (80, 80, 150), enemy.pos, HEARING_RANGE, 1)

        player.draw(screen)
        enemy.draw(screen)

        # UI texte
        font = pygame.font.SysFont(None, 22)
        text_lines = [
            "ZQSD / Fleches : bouger le joueur",
            "SPACE : tirer (cooldown 5s) si l'ennemi est dans le cercle jaune",
            "N : faire du bruit a la position du curseur (si dans le cercle bleu clair)",
            "R : relancer une nouvelle partie",
            f"HP Joueur : {player.hp}/{PLAYER_MAX_HP}",
            f"HP Ennemi : {enemy.hp}/{ENEMY_MAX_HP}",
            "Ennemi BT : voit -> tire, sous le feu -> tire, bruit -> s'y dirige,",
            "           sinon -> dernier point connu, sinon -> patrouille",
            "L'ennemi est STUN quand tu le touches (il ne peut pas tirer/agir).",
        ]

        if win:
            text_lines.append(">>> Tu as gagne ! (Ennemi touche 5 fois) - Appuie sur R pour rejouer")
        if lose:
            text_lines.append(">>> Tu as perdu ! (Touche 3 fois) - Appuie sur R pour rejouer")

        y = 5
        for line in text_lines:
            surf = font.render(line, True, (230, 230, 230))
            screen.blit(surf, (5, y))
            y += 18

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
