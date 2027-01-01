import unittest

from crafter import Env, objects


class CombatTest(unittest.TestCase):

  def setUp(self):
    self.env = Env(area=(16, 16), seed=0)
    self.env.reset()
    self.world = self.env._world
    self.player = self.env._player
    for obj in self.world.objects:
      if obj is not self.player:
        self.world.remove(obj)
    # Keep the zombie adjacent and put the skeleton on a firing turn.
    self.world.random.seed(1)

  def hit_zombie(self, health):
    pos = self.player.pos + self.player.facing
    zombie = objects.Zombie(self.world, pos, self.player)
    zombie.health = health
    self.world.add(zombie)
    _, reward, _, info = self.env.step(self.env.action_names.index('do'))
    return zombie, reward, info

  def test_defeated_zombie_does_not_attack(self):
    health = self.player.health
    zombie, reward, info = self.hit_zombie(1)
    self.assertTrue(zombie.removed)
    self.assertEqual(info['achievements']['defeat_zombie'], 1)
    self.assertEqual(info['inventory']['health'], health)
    self.assertEqual(reward, 1.0)

  def test_surviving_zombie_attacks(self):
    health = self.player.health
    zombie, _, info = self.hit_zombie(2)
    self.assertFalse(zombie.removed)
    self.assertEqual(info['inventory']['health'], health - 2)

  def hit_skeleton(self, health):
    # An incoming arrow hits before the skeleton gets its turn.
    pos = self.player.pos + (4, 0)
    self.world[pos - (1, 0)] = 'grass'
    arrow = objects.Arrow(self.world, pos - (1, 0), (1, 0))
    self.world.add(arrow)
    skeleton = objects.Skeleton(self.world, pos, self.player)
    skeleton.health = health
    self.world.add(skeleton)
    self.env.step(self.env.action_names.index('noop'))
    self.assertTrue(arrow.removed)
    arrows = [obj for obj in self.world.objects if isinstance(obj, objects.Arrow)]
    return skeleton, arrows

  def test_defeated_skeleton_does_not_shoot(self):
    skeleton, arrows = self.hit_skeleton(2)
    self.assertTrue(skeleton.removed)
    self.assertEqual(len(arrows), 0)

  def test_surviving_skeleton_shoots(self):
    skeleton, arrows = self.hit_skeleton(3)
    self.assertFalse(skeleton.removed)
    self.assertEqual(len(arrows), 1)
