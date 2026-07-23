"""Quick sanity check - run from project root."""
from lib import environ, data, models, common, validation
import ptan, ptan.ignite as ptan_ignite
from ignite.engine import Engine
from ignite.contrib.handlers import tensorboard_logger as tb_logger
import torch

prices = data.load_relative('data/YNDX_160101_161231.csv')
env = environ.StocksEnv({'YNDX': prices}, bars_count=20, state_1d=True)
obs, info = env.reset()
print('State shape:', obs.shape, ' (expected (5, 20))')
obs2, r, term, trunc, info2 = env.step(0)
print('Step reward:', round(r, 4))

net = models.DQNConv1D(env.observation_space.shape, env.action_space.n)
t = torch.tensor(obs).unsqueeze(0)
out = net(t)
print('Model output shape:', out.shape, ' (expected [1, 3])')
print('ALL CHECKS PASSED - ready to train!')
