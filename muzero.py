"""MuZero reimplementation in JAX / MCTX.

Consolidated from the step-by-step ablation in muzero_ablate.py (which keeps the
full history of every change, flagged with ### tags). See the README for the
recommended settings, results on Acrobot and notes on hyperparameter tuning.
"""

import os
import pickle
import random
import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import chex
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorflow_probability.substrates.jax.distributions as tfd  # TODO: can be removed once transitioned to AZ loss
from absl import app, logging

import mctx_dist as mctx
import replay_buffers
import running_statistics
from envs import (
    MuZeroTransition,
    has_discrete_action_space,
    is_atari_env,
)

# from envs.brax_v1_wrappers import wrap_for_training
from envs.brax_wrappers import EvalWrapper, VmapWrapper, wrap_for_training
from envs.pomdp_wrappers import (
    HistoryWrapper,
    ObservationSubsetWrapper,
    RecurrentStateSlotWrapper,
)
from gymnax import gymnax
from gymnax.gymnax.wrappers.brax import GymnaxToBraxWrapper, State
from networks.distributions import (
    DiscreteDistribution,
    NormalTanhDistribution,
    ParametricDistribution,
    PolicyNormalDistribution,
)
from networks.networks import (
    ActivationFn,
    FeedForwardNetwork,
    make_dynamics_network,
    make_history_gru_representation_function,
    make_policy_network,
    make_representation_function,
    make_value_network,
)
from networks.policy import BaseDynamicsFn, BaseRepresentationFn, ForwardPass, Policy


class Config:
    # experiment
    experiment_name = "base_short"
    seed = 22
    platform = "cpu"  # CPU or GPU
    capture_video = False
    write_logs_to_file = False
    save_model = False
    save_scores = False

    # environment
    env_id = "Acrobot-v1"  # CartPole-v1, Breakout-MinAtar, MountainCar-v0, Acrobot-v1
    num_envs = 16
    normalize_observations = True
    action_repeat = 1

    # ### PARTIAL OBSERVABILITY / MEMORY (envs/pomdp_wrappers.py, README "Partial
    # ### observability"). All off by default (env unchanged, bit-identical).
    # keep only these observation entries; None = full observation. Acrobot
    # without the angular velocities (POMDP): (0, 1, 2, 3)
    observation_indices: Sequence[int] | None = None
    # history stacking as in MuZero: the observation becomes the last
    # history_length frames [obs, one-hot previous action, valid flag]. 1 = off
    history_length: int = 1
    history_actions: bool = True
    # representation over the observation: "mlp" (MLP on the flat input, with
    # history_length > 1 = MuZero's stacked history) or "gru" (GRU over the
    # history_length frames, needs history_length > 1)
    representation_type: str = "mlp"
    rnn_hidden_size: int = 64
    # "gru" only: carry the GRU state through the episode (memory beyond the
    # window). The state before the oldest window frame is stored with every
    # transition and the representation runs from it through the window
    # (R2D2-style stored state, the window is the burn-in, with gradients).
    # history_length >= 1; needs learned_dynamics_search, no planning_diagnostics
    rnn_carry_state: bool = False
    eval_env = True
    num_resets_per_eval = 0
    eval_every = 20
    deterministic_eval = True
    num_eval_envs = 64
    episode_length = 500

    # MCTS
    num_simulations = 50  # 100 is slightly better and twice as slow
    max_num_considered_actions = 16  # only used by the Gumbel search (see run_search)
    # ### SEARCH POLICY (2026-12-02): "sampled" = mctx.sampled_muzero_policy (Sampled
    # ### MuZero: empirical prior from 100 samples at every node); "muzero" =
    # ### mctx.muzero_policy (original MuZero PUCT, exact softmax prior). Runs before
    # ### 2026-12-02 used "sampled" with a bug in mctx_dist (raw logits as the prior
    # ### below the root), see README "Search policy".
    # CHANGED 2026-12-02: default "sampled" -> "muzero". MuZero with the fixed
    # sampled search ended at -83 on seeds 22 and 23, plain PUCT at -61.4 / -63.1.
    search_policy: str = "muzero"
    # Search on the learned model (MuZero). False: oracle ablation, the search
    # runs on the true environment (AlphaZero-style), the networks are unchanged.
    learned_dynamics_search: bool = True

    # value targets: GAE(lambda) over the stored MCTS search values (as in
    # alphazero.py). use_gae = False -> n-step returns bootstrapped from the stored
    # search values (NOTE: the n-step path still treats time limits as terminal).
    use_gae = True
    gae_lambda = 0.95
    n_step_gamma = 0.99
    n_step_n = 5

    # value head (mutually exclusive options):
    #   categorical_value = False, num_atoms = 1  -> scalar head, MSE loss
    #   categorical_value = False, num_atoms > 1  -> quantile-regression head with
    #       num_atoms quantiles, quantile Huber loss (kappa = qr_kappa), as in
    #       AlphaTensor. The search uses the quantile mean. Best head on Acrobot:
    #       -60.4 ... -61.1 on seeds 22-25 with plain PUCT (scalar -61.2 ... -63.1).
    #   categorical_value = True                  -> categorical head, two-hot
    #       cross-entropy over the support below (MuZero Appendix F).
    # CHANGED 2026-11-17: default 8 (QR) -> 1 (scalar). The scalar head reached the
    # -62 strategy in 3 of 3 runs (seeds 22, 23, seed 22 + reanalyze), QR in 2 of 4.
    # CHANGED 2026-12-03: default back to 8 (QR). The 2026-11-17 runs used the buggy
    # sampled search (see search_policy). With plain PUCT, QR ended at -60.4 ... -61.1
    # on 4 of 4 seeds and beat the scalar head on every seed (mean -60.7 vs -62.5).
    num_atoms: int = 8
    qr_kappa: float = 1.0
    categorical_value: bool = False
    # categorical supports: range (+-max, in h-space) and atom spacing.
    # None -> MuZero's Atari support: 601 integer atoms (+-300, step 1).
    # Acrobot: |V| <= ~120 -> h in [-10, 10]; rewards {-1, 0} -> h in [-0.42, 0].
    value_support_max: float | None = 10.0  # only used if categorical_value
    value_support_step: float = 0.25  # -> 81 atoms
    reward_support_max: float | None = None  # None = 601 atoms
    reward_support_step: float = 0.25  # e.g. reward_support_max=2.0 -> 17 atoms
    # False -> MuZero: two-hot in h-space, decoded as h^-1(E[i]); biased towards
    # smaller |V| under noisy targets (Jensen). True -> DreamerV3-style: same
    # atoms, two-hot and decoding in raw value space (unbiased mean).
    value_raw_space_twohot: bool = False

    # unrolled loss
    loss_unroll_length: int = 5  # predictions at k = 0..U-1
    # gradient through each recurrent hidden state fed into the next dynamics
    # call is scaled by this factor (MuZero: scale_gradient(hidden_state, 0.5))
    dynamics_gradient_scale: float = 0.5
    # weight of -cos(predicted embedding, stop_grad(representation(real obs)))
    # for unroll steps k >= 1 (EfficientZero uses 2.0, there with an extra
    # projection head). Not part of the original MuZero.
    consistency_loss_coef: float = 0.0
    vf_cost = 0.5
    l2_coef = 1e-4  # L2 on weight matrices only (not on biases / LayerNorm)

    # evaluation: eval/* acts with the most visited root action and no root
    # Dirichlet noise (MuZero). eval_argmax_q = True additionally evaluates with
    # argmax Q over visited root actions and root noise, logged as eval_argmax_q/*.
    eval_argmax_q: bool = False
    # True: at each eval, play episodes with the learned-model search and also run
    # the true-environment search from the same states; logs diag/* (agreement,
    # regret, root Q errors, goal detection, value drift k=1..8, tree depth).
    # Eval only, roughly doubles eval time.
    planning_diagnostics: bool = False

    # reanalyze (MuZero Reanalyze, adapted to the stored GAE targets): each
    # training step, reanalyze_windows_per_step random windows of stored
    # consecutive transitions (unroll_length x num_envs, like one acting unroll)
    # are searched again with the current networks; their policy targets, search
    # values (-> GAE value targets), unroll targets and replay priorities are
    # recomputed and written back into the buffer. Each window costs as much
    # search as one acting unroll. Requires learned_dynamics_search and
    # num_resets_per_eval = 0 (continuous trajectories in the buffer).
    reanalyze: bool = False
    reanalyze_windows_per_step: int = 1
    reanalyze_dirichlet_fraction: float = 0.25  # root noise, as when acting

    # replay buffer
    min_replay_size: int = 8192
    max_replay_size: int | None = 32768
    replay_buffer_batch_size: int = 128
    # priority = (|value error| + per_reward_priority_weight * |reward error|
    #             + per_epsilon) ** per_alpha
    # (reward error = one-step reward prediction error of the model; it lets the
    # agent bootstrap from rare goal transitions). IS weights are normalised
    # within the sampled batch and scale the whole loss.
    per_alpha: float = 0.6
    per_importance_sampling: bool = True
    per_importance_sampling_beta: float = 0.4  # used if per_beta_anneal = False
    per_epsilon: float = 1e-6
    per_reward_priority_weight: float = 1.0
    # anneal the IS exponent beta from per_beta_start to per_beta_end over
    # training (EfficientZero: alpha 0.6, beta 0.4 -> 1)
    per_beta_anneal: bool = True
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0

    # algorithm hyperparameters
    total_timesteps = int(1e6)
    learning_rate = 1e-3
    unroll_length = 128
    # lr schedules count optimizer updates (not env steps).
    # late_lr_decay: constant lr for the first lr_decay_start_frac of the updates,
    # then linear decay to 1%. Otherwise, anneal_lr: linear decay to 1% over all
    # updates (can freeze a suboptimal strategy); else constant.
    late_lr_decay: bool = True
    lr_decay_start_frac: float = 0.8
    anneal_lr = True
    num_minibatches = 128
    update_epochs = (
        1  # NOTE: no reason to increase this, just increase sample size instead
    )
    max_grad_norm = 50  # safety net; 0.5 clipped almost every update

    # policy params
    embedding_size: int = 64
    policy_hidden_layer_sizes: Sequence[int] = (32,) * 4
    value_hidden_layer_sizes: Sequence[int] = (256,) * 5
    representation_hidden_layer_sizes: Sequence[int] = (64,) * 2
    reward_hidden_layer_sizes: Sequence[int] = (64,) * 2
    nstate_hidden_layer_sizes: Sequence[int] = (64,) * 2
    activation: ActivationFn = nn.swish
    squash_distribution: bool = True

    # atari params
    atari_dense_layer_sizes: Sequence[int] = (256,)


InferenceParams = tuple[running_statistics.NestedMeanStd, Any]  # Not used
Metrics = Mapping[str, jnp.ndarray]
ReplayBufferState = Any

_PMAP_AXIS_NAME = "i"


def _unpmap(v):
    return jax.tree_util.tree_map(lambda x: x[0], v)


def _strip_weak_type(tree):
    # in order to avoid extra jit recompilations we strip all weak types from user input
    def f(leaf):
        leaf = jnp.asarray(leaf)
        return leaf.astype(leaf.dtype)

    return jax.tree_util.tree_map(f, tree)


@flax.struct.dataclass
class AZNetworkParams:
    """Contains training state for the learner."""

    policy: Any
    value: Any
    representation: Any
    dynamics: Any
    feature_extractor: Any


@flax.struct.dataclass
class AZNetworks:
    policy_network: FeedForwardNetwork
    value_network: FeedForwardNetwork
    representation_network: FeedForwardNetwork
    dynamics_network: FeedForwardNetwork
    parametric_action_distribution: ParametricDistribution | DiscreteDistribution


@flax.struct.dataclass
class AtariAZNetworkParams:
    """Contains training state for the learner."""

    feature_extractor: Any
    policy: Any
    value: Any


@flax.struct.dataclass
class AtariAZNetworks:
    feature_extractor: FeedForwardNetwork
    policy_network: FeedForwardNetwork
    value_network: FeedForwardNetwork
    parametric_action_distribution: ParametricDistribution | DiscreteDistribution


@flax.struct.dataclass
class TrainingState:
    """Contains training state for the learner."""

    optimizer_state: optax.OptState
    params: AZNetworkParams | AtariAZNetworkParams
    normalizer_params: running_statistics.RunningStatisticsState
    env_steps: jnp.ndarray


def make_inference_fn(az_networks: AZNetworks | AtariAZNetworks):
    """Creates params and inference function for the agent."""

    def make_policy(
        params: Any,
        deterministic: bool = False,
        use_feature_extractor: bool = False,
    ) -> Policy:
        policy_network = az_networks.policy_network
        parametric_action_distribution = az_networks.parametric_action_distribution
        if use_feature_extractor:
            shared_feature_extractor = az_networks.feature_extractor
        normalizer_params, policy_params, feature_extractor_params = params

        @jax.jit  # TODO jit needed ?
        def policy(
            observations: jnp.ndarray, key_sample: jnp.ndarray
        ) -> tuple[jnp.ndarray, Mapping[str, Any]]:
            if use_feature_extractor:
                observations = shared_feature_extractor.apply(
                    normalizer_params, feature_extractor_params, observations
                )
            logits = policy_network.apply(
                normalizer_params, policy_params, observations
            )
            if deterministic:
                return az_networks.parametric_action_distribution.mode(logits), {}
            raw_actions = parametric_action_distribution.sample_no_postprocessing(
                logits, key_sample
            )
            log_prob = parametric_action_distribution.log_prob(logits, raw_actions)
            postprocessed_actions = parametric_action_distribution.postprocess(
                raw_actions
            )
            return postprocessed_actions, {
                "log_prob": log_prob,
                "raw_action": raw_actions,
            }

        return policy

    return make_policy


def make_forward_fn(az_networks: AZNetworks | AtariAZNetworks):
    """Creates params and inference function for the agent."""

    def make_forward(
        params: Any,
        use_feature_extractor: bool = False,
    ) -> ForwardPass:
        policy_network = az_networks.policy_network
        value_network = az_networks.value_network
        if use_feature_extractor:
            shared_feature_extractor = az_networks.feature_extractor
        normalizer_params, policy_params, value_params, feature_extractor_params = (
            params
        )

        @jax.jit  # TODO jit needed ?
        def forward_networks(
            observations: jnp.ndarray,
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            if use_feature_extractor:
                observations = shared_feature_extractor.apply(
                    normalizer_params, feature_extractor_params, observations
                )

            logits = policy_network.apply(
                normalizer_params, policy_params, observations
            )
            value = value_network.apply(normalizer_params, value_params, observations)
            # categorical head: decode the logits to a scalar value; scalar and
            # quantile heads output values directly
            if Config.categorical_value:
                value = decode_value_logits(value)

            return logits, value

        return forward_networks

    return make_forward


class RecurrentRepresentation:
    """representation_fn(obs) -> embedding, plus advance(obs) -> next stored
    GRU state (Config.rnn_carry_state)."""

    def __init__(self, representation_fn, advance):
        self._representation_fn = representation_fn
        self.advance = advance

    def __call__(self, observations):
        return self._representation_fn(observations)


def make_representation_fn(az_networks: AZNetworks | AtariAZNetworks):
    """Creates params and inference function for the agent."""

    def make_representation(params: Any) -> BaseRepresentationFn:
        representation_network = az_networks.representation_network
        normalizer_params, representation_params = params

        @jax.jit  # TODO jit needed ?
        def representation_fn(
            observations: jnp.ndarray,
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            hidden_state = representation_network.apply(
                normalizer_params, representation_params, observations
            )
            return hidden_state

        # ### CARRIED GRU STATE: the representation also gives the next step's
        # ### stored GRU state (used by actor_step)
        if hasattr(representation_network, "advance"):
            advance = jax.jit(
                lambda observations: representation_network.advance(
                    normalizer_params, representation_params, observations
                )
            )
            return RecurrentRepresentation(representation_fn, advance)
        return representation_fn

    return make_representation


def make_dynamics_fn(az_networks: AZNetworks | AtariAZNetworks):
    """Creates params and inference function for the agent."""

    def make_dynamics(params: Any) -> BaseDynamicsFn:
        dynamics_network = az_networks.dynamics_network
        normalizer_params, dynamics_params = params

        @jax.jit  # TODO jit needed ?
        def dynamics_fn(
            observations: jnp.ndarray, actions: jnp.ndarray
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            reward, hidden_state = dynamics_network.apply(
                normalizer_params, dynamics_params, observations, actions
            )
            # decode the categorical reward head: h^-1(E[i])
            reward = logits_to_scalar_expectation(
                reward, support_max=reward_support()[1]
            )
            return jnp.mean(reward, axis=-1), hidden_state

        return dynamics_fn

    return make_dynamics


def make_az_networks(
    observation_size: Sequence[int] | int,
    embedding_size: int,
    action_size: int,
    num_atoms: int,
    preprocess_observation_fn: Callable,
    policy_hidden_layer_sizes: Sequence[int] = (32,) * 4,
    value_hidden_layer_sizes: Sequence[int] = (256,) * 5,
    representation_hidden_layer_sizes: Sequence[int] = (256,) * 5,
    reward_hidden_layer_sizes: Sequence[int] = (256,) * 5,
    nstate_hidden_layer_sizes: Sequence[int] = (256,) * 5,
    activation: ActivationFn = nn.swish,
    sqash_distribution: bool = True,
    discrete_policy: bool = False,
    shared_feature_extractor: bool = False,
    feature_extractor_dense_hidden_layer_sizes: Sequence[int] | None = (512,),
) -> AZNetworks | AtariAZNetworkParams:
    """Make networks with preprocessor."""
    # categorical and quantile heads are mutually exclusive
    assert not (Config.categorical_value and Config.num_atoms > 1), (
        "categorical_value requires num_atoms == 1 (num_atoms > 1 = QR head)"
    )
    if discrete_policy:
        parametric_action_distribution = DiscreteDistribution(param_size=action_size)
    elif sqash_distribution:
        parametric_action_distribution = NormalTanhDistribution(event_size=action_size)
    else:
        parametric_action_distribution = PolicyNormalDistribution(
            event_size=action_size
        )
    # representation: MLP with LayerNorm output; policy / value / dynamics
    # operate on the embedding
    if Config.representation_type == "gru":
        # ### HISTORY GRU: recurrent representation over the frame history
        representation_network = make_history_gru_representation_function(
            obs_size=observation_size,
            frame_size=(
                observation_size[-1]
                - (Config.rnn_hidden_size if Config.rnn_carry_state else 0)
            )
            // Config.history_length,
            embedding_dim=embedding_size,
            preprocess_observation_fn=preprocess_observation_fn,
            hidden_layer_sizes=representation_hidden_layer_sizes,
            rnn_hidden_size=Config.rnn_hidden_size,
            activation=activation,
            carry_state=Config.rnn_carry_state,
        )
    elif Config.representation_type == "mlp":
        representation_network = make_representation_function(
            obs_size=observation_size,
            embedding_dim=embedding_size,
            preprocess_observation_fn=preprocess_observation_fn,
            hidden_layer_sizes=representation_hidden_layer_sizes,
            activation=activation,
        )
    else:
        raise ValueError(f"unknown representation_type {Config.representation_type!r}")
    hidden_size = (embedding_size,)
    dynamics_network = make_dynamics_network(
        embedding_size=hidden_size[0],
        num_actions=action_size,
        num_reward_atoms=reward_support()[0],
        preprocess_observation_fn=lambda x, y: x,
        hidden_layer_sizes_reward=reward_hidden_layer_sizes,
        hidden_layer_sizes_next_state=nstate_hidden_layer_sizes,
        activation=activation,
    )
    policy_network = make_policy_network(
        parametric_action_distribution.param_size,
        hidden_size,
        preprocess_observation_fn=lambda x, y: x,
        hidden_layer_sizes=policy_hidden_layer_sizes,
        activation=activation,
    )
    value_network = make_value_network(
        hidden_size,
        # categorical: one logit per atom; otherwise num_atoms quantiles
        # (1 = scalar MSE head)
        num_atoms=value_support()[0] if Config.categorical_value else Config.num_atoms,
        preprocess_observation_fn=lambda x, y: x,
        hidden_layer_sizes=value_hidden_layer_sizes,
        activation=activation,
    )

    return AZNetworks(
        policy_network=policy_network,
        value_network=value_network,
        representation_network=representation_network,
        dynamics_network=dynamics_network,
        parametric_action_distribution=parametric_action_distribution,
    )


# Search construction is shared by actor_step and the planning diagnostics,
# which run the model-based and the true-environment search on the same states.
def run_search(
    env_state: State,
    root_embedding: jnp.ndarray,
    prior_logits: jnp.ndarray,
    value: jnp.ndarray,
    forward: ForwardPass,
    representation_fn: BaseRepresentationFn,
    dynamics_fn: BaseDynamicsFn,
    rollout_env: Any,
    search_rng: jnp.ndarray,
    use_learned_model: bool,
    dirichlet_fraction: float,
):
    """Runs MCTS on the learned model (MuZero) or on the true env (oracle)."""
    # use_learned_model = True -> MuZero search: root embedding =
    # representation(obs), leaves via the learned dynamics network, discount =
    # gamma everywhere (the model has no terminal signal; after a real
    # termination it is trained on absorbing states with reward 0).
    # False -> oracle: the search runs on the true environment.
    if use_learned_model:
        root = mctx.RootFnOutput(
            prior_logits=prior_logits,
            value=value,
            embedding=root_embedding,
        )

        def recurrent_fn(params, rng_key, action, embedding):
            # environment (model)
            reward, nstate = dynamics_fn(embedding, action)

            # policy & value networks
            prior_logits, value = forward(nstate)

            # Create the new MCTS node.
            recurrent_fn_output = mctx.RecurrentFnOutput(
                reward=reward,
                # no terminal prediction: constant discount
                discount=Config.n_step_gamma * jnp.ones_like(reward),
                # prior for the new state
                prior_logits=prior_logits,
                # value for the new state
                value=value,
            )

            # Return the new node and the new hidden state.
            return recurrent_fn_output, nstate

    else:
        root = mctx.RootFnOutput(
            prior_logits=prior_logits,
            value=value,
            # The embedding is used only to implement the MuZero model.
            embedding=env_state,
        )

        def recurrent_fn(params, rng_key, action, embedding):
            # environment (model)
            env_state = embedding
            nstate = rollout_env.step(env_state, action)

            # policy & value networks
            embedding = representation_fn(nstate.obs)
            prior_logits, value = forward(embedding)

            # Create the new MCTS node.
            recurrent_fn_output = mctx.RecurrentFnOutput(
                reward=nstate.reward,
                # discount when terminal state reached
                discount=Config.n_step_gamma
                * jnp.where(
                    nstate.info["truncation"],
                    jnp.ones_like(nstate.done),
                    1 - nstate.done,
                ),
                # prior for the new state
                prior_logits=prior_logits,
                # value for the new state
                value=value,
            )

            # Return the new node and the new environment.
            return recurrent_fn_output, nstate

    # Running the search (alternative: Gumbel MuZero).
    # policy_output = mctx.gumbel_muzero_policy(
    #     params=(),
    #     rng_key=search_rng,
    #     root=root,
    #     recurrent_fn=recurrent_fn,
    #     num_simulations=Config.num_simulations,
    #     max_num_considered_actions=Config.max_num_considered_actions,
    #     qtransform=partial(
    #         mctx.qtransform_completed_by_mix_value,
    #         use_mixed_value=False),
    # )

    # ### SEARCH POLICY
    search_policies = {
        "sampled": mctx.sampled_muzero_policy,
        "muzero": mctx.muzero_policy,
    }
    if Config.search_policy not in search_policies:
        raise ValueError(f"unknown search_policy {Config.search_policy!r}")
    return search_policies[Config.search_policy](
        params=(),
        rng_key=search_rng,
        root=root,
        recurrent_fn=recurrent_fn,
        num_simulations=Config.num_simulations,
        dirichlet_fraction=dirichlet_fraction,
        dirichlet_alpha=0.3,
        pb_c_init=1.25,
        pb_c_base=19652,
        temperature=1.0,
    )


def actor_step(
    env: GymnaxToBraxWrapper,
    rollout_env: Any,
    env_state: State,
    forward: ForwardPass,
    representation_fn: BaseRepresentationFn,
    dynamics_fn: BaseDynamicsFn,
    key: jnp.ndarray,
    deterministic_actions: bool = False,
    extra_fields: Sequence[str] = (),
    # deterministic action: most visited root action and no root noise (MuZero)
    # instead of argmax Q
    visit_count_actions: bool = False,
) -> tuple[State, MuZeroTransition]:
    """Collect data."""

    key, _logits_rng, search_rng = jax.random.split(key, 3)  # (keeps the rng streams)

    # logits at root produced by the prior policy
    obs, real_obs = env_state.obs, env_state.real_obs
    if Config.rnn_carry_state:
        # ### CARRIED GRU STATE: agent observation = [stored GRU state, frames]
        obs = jnp.concatenate([env_state.info["rnn_carry"], env_state.obs], axis=-1)
        real_obs = obs
    root_embedding = representation_fn(obs)
    prior_logits, value = forward(root_embedding)

    policy_output = run_search(
        env_state,
        root_embedding,
        prior_logits,
        value,
        forward,
        representation_fn,
        dynamics_fn,
        rollout_env,
        search_rng,
        use_learned_model=Config.learned_dynamics_search,
        dirichlet_fraction=0.0 if visit_count_actions else 0.25,
    )

    actions = policy_output.action
    action_weights = policy_output.action_weights
    qvalues = jnp.mean(policy_output.search_tree.summary().qvalues, axis=-1)
    masked_qvalues = jnp.where(action_weights, qvalues, -jnp.inf)
    if visit_count_actions:
        best_actions = jnp.argmax(action_weights, axis=-1).astype(jnp.int32)
    else:
        best_actions = jnp.argmax(masked_qvalues, axis=-1).astype(jnp.int32)
    actions = jax.lax.select(deterministic_actions, best_actions, actions)

    search_value = policy_output.search_tree.summary().value

    # search diagnostics (logged as training/search_*)
    # search_entropy: entropy of the search policy (action_weights)
    # prior_entropy:  entropy of the prior policy at the root
    # root_q_spread:  max - min root Q over visited actions
    root_visit_counts = policy_output.search_tree.summary().visit_counts
    visited = root_visit_counts > 0
    search_entropy = -jnp.sum(
        jnp.where(action_weights > 0, action_weights * jnp.log(action_weights), 0.0),
        axis=-1,
    )
    prior_entropy = tfd.Categorical(logits=prior_logits).entropy()
    root_q_spread = jnp.max(jnp.where(visited, qvalues, -jnp.inf), axis=-1) - jnp.min(
        jnp.where(visited, qvalues, jnp.inf), axis=-1
    )

    policy_extras = {
        "prior_log_prob": tfd.Categorical(logits=prior_logits).log_prob(actions),
        "raw_action": actions,
        "search_entropy": search_entropy,
        "prior_entropy": prior_entropy,
        "root_q_spread": root_q_spread,
    }

    nstate = env.step(env_state, actions)
    next_observation = nstate.real_obs
    if Config.rnn_carry_state:
        # ### CARRIED GRU STATE: next stored state = one GRU step on the oldest
        # ### frame; zero where the episode ended (the next obs is a reset)
        next_carry = representation_fn.advance(obs)
        next_observation = jnp.concatenate([next_carry, nstate.real_obs], axis=-1)
        ended = jnp.reshape(nstate.done, nstate.done.shape + (1,)) > 0
        nstate = nstate.replace(
            info={**nstate.info, "rnn_carry": jnp.where(ended, 0.0, next_carry)}
        )
    batch_shape = nstate.reward.shape
    state_extras = {x: nstate.info[x] for x in extra_fields}
    return (
        nstate,
        MuZeroTransition(  # pytype: disable=wrong-arg-types  # jax-ndarray
            observation=obs,
            real_obs=real_obs,
            action=actions,
            reward=nstate.reward,
            discount=1 - nstate.done,
            next_observation=next_observation,  # nstate.obs
            target_policy_probs=action_weights,
            search_value=search_value,
            value_prefix_target=jnp.zeros_like(nstate.reward),
            bootstrap_observation=jnp.zeros_like(obs),
            bootstrap_value=value,  # NOTE: we overload here to save space
            bootstrap_discount=jnp.ones_like(1 - nstate.done),
            extras={"policy_extras": policy_extras, "state_extras": state_extras},
            priority=jnp.ones_like(nstate.done),
            weight=jnp.ones_like(nstate.done),
            unroll_obs=jnp.zeros(
                batch_shape + (Config.loss_unroll_length,) + obs.shape[1:]
            ),
            policy_targets=jnp.zeros(
                batch_shape + (Config.loss_unroll_length, action_weights.shape[-1])
            ),
            value_prefix_targets=jnp.zeros(batch_shape + (Config.loss_unroll_length,)),
            bootstrap_discounts=jnp.zeros(batch_shape + (Config.loss_unroll_length,)),
            bootstrap_values=jnp.zeros(
                batch_shape + (Config.loss_unroll_length,) + value.shape[1:]
            ),
            bootstrap_observations=jnp.zeros(
                batch_shape + (Config.loss_unroll_length,) + obs.shape[1:]
            ),
            reward_targets=jnp.zeros(
                batch_shape + (Config.loss_unroll_length,) + nstate.reward.shape[1:]
            ),
            unroll_actions=jnp.zeros(
                batch_shape + (Config.loss_unroll_length,) + actions.shape[1:]
            ),
            unroll_mask=jnp.zeros(batch_shape + (Config.loss_unroll_length,)),
            terminal_mask=jnp.zeros(batch_shape + (Config.loss_unroll_length,)),
        ),
    )


def generate_unroll(
    env: GymnaxToBraxWrapper,
    rollout_env: Any,
    env_state: State,
    forward: ForwardPass,
    representation_fn: BaseRepresentationFn,
    dynamics_fn: BaseDynamicsFn,
    key: jnp.ndarray,
    unroll_length: int,
    deterministic_actions: bool = False,
    extra_fields: Sequence[str] = (),
    visit_count_actions: bool = False,
) -> tuple[State, MuZeroTransition]:
    """Collect trajectories of given unroll_length."""

    @jax.jit
    def f(carry, unused_t):
        state, current_key = carry
        current_key, next_key = jax.random.split(current_key)
        nstate, transition = actor_step(
            env,
            rollout_env,
            state,
            forward,
            representation_fn,
            dynamics_fn,
            current_key,
            deterministic_actions=deterministic_actions,
            extra_fields=extra_fields,
            visit_count_actions=visit_count_actions,
        )
        return (nstate, next_key), transition

    (final_state, _), data = jax.lax.scan(f, (env_state, key), (), length=unroll_length)
    return final_state, data


class Evaluator:
    """Class to run evaluations."""

    def __init__(
        self,
        eval_env: GymnaxToBraxWrapper,
        rollout_env: Any,
        eval_forward_fn: Callable[[Any], Policy],
        eval_representation_fn: BaseRepresentationFn,
        eval_dynamics_fn: BaseDynamicsFn,
        num_eval_envs: int,
        episode_length: int,
        action_repeat: int,
        key: jnp.ndarray,
        deterministic_eval: bool = True,
        visit_count_actions: bool = True,
    ):
        """Init.

        Args:
            eval_env: Batched environment to run evals on.
            eval_policy_fn: Function returning the policy from the policy parameters.
            num_eval_envs: Each env will run 1 episode in parallel for each eval.
            episode_length: Maximum length of an episode.
            action_repeat: Number of physics steps per env step.
            key: RNG key.
            deterministic_eval: whether to choose actions deterministically.
            visit_count_actions: deterministic action = most visited root action
                without root noise (True, MuZero) or argmax Q with root noise.
        """
        self._key = key
        self._eval_walltime = 0.0

        eval_env = EvalWrapper(eval_env)

        def generate_eval_unroll(policy_params: Any, key: jnp.ndarray) -> State:
            reset_keys = jax.random.split(key, num_eval_envs)
            eval_first_state = eval_env.reset(reset_keys)

            (
                normalizer_params,
                policy_params,
                value_params,
                feature_extractor_params,
                representation_params,
                dynamics_params,
            ) = policy_params

            return generate_unroll(
                eval_env,
                rollout_env,
                eval_first_state,
                eval_forward_fn(
                    (
                        jnp.zeros(1),
                        policy_params,
                        value_params,
                        feature_extractor_params,
                    )
                ),
                eval_representation_fn((normalizer_params, representation_params)),
                eval_dynamics_fn((jnp.zeros(1), dynamics_params)),
                key,
                unroll_length=episode_length // action_repeat,
                deterministic_actions=deterministic_eval,
                visit_count_actions=visit_count_actions,
            )[0]

        self._generate_eval_unroll = jax.jit(generate_eval_unroll)
        self._steps_per_unroll = episode_length * num_eval_envs

    def run_evaluation(
        self,
        policy_params: Any,
        training_metrics: Metrics,
        aggregate_episodes: bool = True,
    ) -> Metrics:
        """Run one epoch of evaluation."""
        self._key, unroll_key = jax.random.split(self._key)

        t = time.time()
        eval_state = self._generate_eval_unroll(policy_params, unroll_key)
        eval_metrics = eval_state.info["eval_metrics"]
        eval_metrics.active_episodes.block_until_ready()
        epoch_eval_time = time.time() - t
        metrics = {}
        for fn in [np.mean, np.std]:
            suffix = "_std" if fn == np.std else ""
            metrics.update(
                {
                    f"eval/episode_{name}{suffix}": (
                        float(fn(value)) if aggregate_episodes else value
                    )
                    for name, value in eval_metrics.episode_metrics.items()
                }
            )
        metrics["eval/avg_episode_length"] = float(np.mean(eval_metrics.episode_steps))
        metrics["eval/epoch_eval_time"] = np.round(epoch_eval_time)
        metrics["eval/sps"] = np.round(self._steps_per_unroll / epoch_eval_time)
        self._eval_walltime = self._eval_walltime + epoch_eval_time
        metrics = {"eval/walltime": self._eval_walltime, **training_metrics, **metrics}

        return metrics  # pytype: disable=bad-return-type  # jax-ndarray


# Planning diagnostics (Config.planning_diagnostics): eval-only, no effect on
# training. Plays episodes acting with the LEARNED-MODEL search (most visited
# action, no root noise, like eval/*) and, from the same real state at
# every step, also runs the TRUE-ENVIRONMENT (oracle) search. Logged as diag/*:
#   action_agreement      fraction of steps where both searches pick the same action
#   oracle_regret         oracle Q(oracle's action) - oracle Q(model's action)
#   root_q_abs_err/bias   model root Q vs oracle root Q (actions visited in both)
#   root_value_diff       model root search value - oracle root search value
#   goal_recall/precision one-step reward model on the real embedding: predicted
#                         reward > -0.5 vs real termination (goal, reward 0)
#   reward_pred_goal/other mean predicted reward on goal / other transitions
#   value_drift_k{k}      |V(k-step predicted embedding) - V(real embedding k
#                         steps later)| along the real trajectory, k = 1..8
#                         (training unrolls k <= loss_unroll_length - 1)
#   tree_depth_max/mean   depth (dynamics steps) of the learned-model search
#                         tree; mean over expanded non-root nodes
#   tree_frac_beyond_unroll fraction of expanded nodes deeper than the
#                         trained unroll (depth > loss_unroll_length - 1)
# Only steps of the first episode per env are counted.
def tree_depth_stats(
    tree: Any, max_trained_depth: int
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Per-env (max depth, mean depth of expanded non-root nodes, fraction of
    expanded non-root nodes deeper than max_trained_depth). Node depth = number
    of dynamics steps from the root embedding. mctx allocates nodes in order, so
    parents[i] < i and one pass over the node axis suffices."""
    parents = tree.parents  # [B, N], NO_PARENT = -1 for root / unused nodes
    num_nodes = parents.shape[1]
    depth = jnp.zeros_like(parents)
    for i in range(1, num_nodes):
        p = parents[:, i]
        parent_depth = jnp.take_along_axis(depth, jnp.maximum(p, 0)[:, None], 1)[:, 0]
        depth = depth.at[:, i].set(jnp.where(p >= 0, parent_depth + 1, 0))
    expanded = (tree.node_visits > 0) & (parents >= 0)  # non-root, visited
    n = jnp.maximum(jnp.sum(expanded, axis=1), 1)
    max_depth = jnp.max(jnp.where(expanded, depth, 0), axis=1)
    mean_depth = jnp.sum(jnp.where(expanded, depth, 0), axis=1) / n
    frac_beyond = jnp.sum(expanded & (depth > max_trained_depth), axis=1) / n
    return max_depth, mean_depth, frac_beyond


class PlanningDiagnostics:
    """Compares learned-model search against true-environment search."""

    def __init__(
        self,
        eval_env: GymnaxToBraxWrapper,
        rollout_env: Any,
        make_forward: Callable,
        make_representation: Callable,
        make_dynamics: Callable,
        num_envs: int,
        episode_length: int,
        key: jnp.ndarray,
        max_drift_steps: int = 8,
    ):
        self._key = key

        def run(policy_params: Any, key: jnp.ndarray) -> Mapping[str, jnp.ndarray]:
            (
                normalizer_params,
                policy_p,
                value_p,
                feature_extractor_p,
                representation_p,
                dynamics_p,
            ) = policy_params
            forward = make_forward(
                (jnp.zeros(1), policy_p, value_p, feature_extractor_p)
            )
            representation_fn = make_representation(
                (normalizer_params, representation_p)
            )
            dynamics_fn = make_dynamics((jnp.zeros(1), dynamics_p))

            reset_key, unroll_key = jax.random.split(key)
            state0 = eval_env.reset(jax.random.split(reset_key, num_envs))

            def step(carry, step_key):
                state, active = carry
                key_model, key_oracle = jax.random.split(step_key)
                root_embedding = representation_fn(state.obs)
                prior_logits, value = forward(root_embedding)
                searches = {}
                for name, use_model, k in (
                    ("model", True, key_model),
                    ("oracle", False, key_oracle),
                ):
                    out = run_search(
                        state,
                        root_embedding,
                        prior_logits,
                        value,
                        forward,
                        representation_fn,
                        dynamics_fn,
                        rollout_env,
                        k,
                        use_learned_model=use_model,
                        dirichlet_fraction=0.0,
                    )
                    summary = out.search_tree.summary()
                    if use_model:  # depth of the learned-model search tree
                        depth_max, depth_mean, depth_frac_beyond = tree_depth_stats(
                            out.search_tree, Config.loss_unroll_length - 1
                        )
                    searches[name] = (
                        jnp.argmax(out.action_weights, axis=-1).astype(jnp.int32),
                        jnp.mean(summary.qvalues, axis=-1),  # [B, A]
                        summary.visit_counts > 0,  # [B, A]
                        jnp.reshape(summary.value, (num_envs, -1)).mean(axis=-1),
                    )
                a_m, q_m, vis_m, v_m = searches["model"]
                a_o, q_o, vis_o, v_o = searches["oracle"]

                both = vis_m & vis_o
                n_both = jnp.maximum(jnp.sum(both, axis=-1), 1)
                q_abs_err = (
                    jnp.sum(jnp.where(both, jnp.abs(q_m - q_o), 0.0), -1) / n_both
                )
                q_bias = jnp.sum(jnp.where(both, q_m - q_o, 0.0), -1) / n_both
                # regret w.r.t. the oracle's own choice (its most visited action),
                # measured with oracle Q; 0 when both searches pick the same action
                q_o_oracle_action = jnp.take_along_axis(q_o, a_o[:, None], -1)[:, 0]
                q_o_model_action = jnp.take_along_axis(q_o, a_m[:, None], -1)[:, 0]
                regret_valid = jnp.take_along_axis(vis_o, a_m[:, None], -1)[:, 0]
                regret = jnp.where(
                    regret_valid, q_o_oracle_action - q_o_model_action, 0.0
                )

                # one-step reward prediction for the taken action on the real embedding
                reward_pred, _ = dynamics_fn(root_embedding, a_m)

                nstate = eval_env.step(state, a_m)
                goal, _ = split_termination_truncation(
                    1.0 - nstate.done, nstate.info["truncation"]
                )
                out = {
                    "active": active,
                    "obs": state.obs,
                    "action": a_m,
                    "done": nstate.done,
                    "agree": (a_m == a_o).astype(jnp.float32),
                    "regret": regret,
                    "regret_valid": regret_valid.astype(jnp.float32),
                    "q_abs_err": q_abs_err,
                    "q_bias": q_bias,
                    "value_diff": v_m - v_o,
                    "goal": goal,
                    "pred_goal": (reward_pred > -0.5).astype(jnp.float32),
                    "reward_pred": reward_pred,
                    "tree_depth_max": depth_max.astype(jnp.float32),
                    "tree_depth_mean": depth_mean,
                    "tree_frac_beyond_unroll": depth_frac_beyond,
                }
                next_active = active * (1.0 - nstate.done)
                return (nstate, next_active), out

            _, traj = jax.lax.scan(
                step,
                (state0, jnp.ones(num_envs)),
                jax.random.split(unroll_key, episode_length),
            )

            act = traj["active"]  # [T, B]

            def masked_mean(x, m):
                return jnp.sum(x * m) / jnp.maximum(jnp.sum(m), 1.0)

            goal = traj["goal"] * act
            pred = traj["pred_goal"] * act
            tp = jnp.sum(goal * pred)
            metrics = {
                "diag/action_agreement": masked_mean(traj["agree"], act),
                "diag/oracle_regret": masked_mean(
                    traj["regret"], act * traj["regret_valid"]
                ),
                "diag/root_q_abs_err": masked_mean(traj["q_abs_err"], act),
                "diag/root_q_bias": masked_mean(traj["q_bias"], act),
                "diag/root_value_diff": masked_mean(traj["value_diff"], act),
                "diag/goal_recall": tp / jnp.maximum(jnp.sum(goal), 1.0),
                "diag/goal_precision": tp / jnp.maximum(jnp.sum(pred), 1.0),
                "diag/num_goals": jnp.sum(goal),
                "diag/reward_pred_goal": masked_mean(traj["reward_pred"], goal),
                "diag/reward_pred_other": masked_mean(
                    traj["reward_pred"], act * (1.0 - traj["goal"])
                ),
                # learned-model search tree depth (dynamics steps from the root)
                "diag/tree_depth_max": masked_mean(traj["tree_depth_max"], act),
                "diag/tree_depth_mean": masked_mean(traj["tree_depth_mean"], act),
                "diag/tree_frac_beyond_unroll": masked_mean(
                    traj["tree_frac_beyond_unroll"], act
                ),
            }

            # value drift along the real trajectory
            T = traj["obs"].shape[0]
            obs_flat = jnp.reshape(traj["obs"], (T * num_envs,) + traj["obs"].shape[2:])
            h_real = representation_fn(obs_flat)  # [T*B, E]
            # quantile mean (identical to [..., 0] for 1 atom)
            v_real = jnp.reshape(jnp.mean(forward(h_real)[1], axis=-1), (T, num_envs))
            h = h_real
            not_done_so_far = act  # valid start: active, no episode end in between
            for k in range(1, max_drift_steps + 1):
                a_prev = jnp.concatenate(
                    [traj["action"][k - 1 :], jnp.zeros((k - 1, num_envs), jnp.int32)]
                )
                done_prev = jnp.concatenate(
                    [traj["done"][k - 1 :], jnp.ones((k - 1, num_envs))]
                )
                _, h = dynamics_fn(h, jnp.reshape(a_prev, (T * num_envs,)))
                not_done_so_far = not_done_so_far * (1.0 - done_prev)
                v_pred = jnp.reshape(jnp.mean(forward(h)[1], axis=-1), (T, num_envs))
                v_target = jnp.concatenate([v_real[k:], jnp.zeros((k, num_envs))])
                valid = not_done_so_far * jnp.concatenate(
                    [jnp.ones((T - k, num_envs)), jnp.zeros((k, num_envs))]
                )
                metrics[f"diag/value_drift_k{k}"] = masked_mean(
                    jnp.abs(v_pred - v_target), valid
                )
            return metrics

        self._run = jax.jit(run)

    def run(self, policy_params: Any) -> Metrics:
        self._key, key = jax.random.split(self._key)
        t = time.time()
        metrics = {k: float(v) for k, v in self._run(policy_params, key).items()}
        metrics["diag/time"] = np.round(time.time() - t)
        return metrics



# Targets and priorities for stored trajectories, shared by acting, the replay
# prefill and reanalyze.
def value_target_fn() -> Callable:
    """GAE(lambda) or n-step value targets over stored search values (Config)."""
    if Config.use_gae:
        return partial(
            compute_gae, lambda_=Config.gae_lambda, discount=Config.n_step_gamma
        )
    return partial(
        n_step_bootstrapped_targets, n=Config.n_step_n, gamma=Config.n_step_gamma
    )


def replay_priorities(
    targets: jnp.ndarray,
    predicted_values: jnp.ndarray,
    data: MuZeroTransition,
    representation_fn: BaseRepresentationFn,
    dynamics_fn: BaseDynamicsFn,
) -> jnp.ndarray:
    """(|value error| + w * |one-step reward error| + eps) ** alpha (reward-aware PER)."""
    return (
        jnp.mean(jnp.abs(targets - predicted_values), axis=-1)
        + Config.per_reward_priority_weight
        * reward_prediction_error(
            representation_fn,
            dynamics_fn,
            data.observation,
            data.action,
            data.reward,
        )
        + Config.per_epsilon
    ) ** Config.per_alpha


def process_unroll(
    data: MuZeroTransition,
    bootstrap_search_value: jnp.ndarray,
    representation_fn: BaseRepresentationFn,
    dynamics_fn: BaseDynamicsFn,
) -> tuple[MuZeroTransition, jnp.ndarray, jnp.ndarray]:
    """Value targets, replay priorities and unroll targets for a trajectory block
    [T, B, ...] of consecutive transitions. Requires data.search_value (root
    search values) and data.bootstrap_value (prior values, used for the
    priorities); bootstrap_search_value [B, ...] is the root search value at the
    state following the block. Returns (data, termination, truncation)."""
    # split done into real termination and truncation (time limit)
    termination, truncation = split_termination_truncation(
        data.discount, data.extras["state_extras"]["truncation"]
    )

    (
        value_prefix_targets,
        bootstrap_observations,
        bootstrap_values,
        bootstrap_discounts,
    ) = value_target_fn()(
        rewards=data.reward,
        discounts=data.discount * (1 - data.extras["state_extras"]["truncation"]),
        # GAE sees truncation separately and only cuts the lambda-chain there
        termination_discount=1.0 - termination,
        observations=data.next_observation,
        values=jnp.concatenate([data.search_value, jnp.array([bootstrap_search_value])]),
    )

    # NOTE: data.bootstap_value is overloaded with the prior values
    targets = (
        jnp.expand_dims(value_prefix_targets, -1)
        + jnp.expand_dims(bootstrap_discounts, -1) * bootstrap_values
    )
    priorities = replay_priorities(
        targets, data.bootstrap_value, data, representation_fn, dynamics_fn
    )

    data = data._replace(
        value_prefix_target=value_prefix_targets,
        bootstrap_observation=bootstrap_observations,
        bootstrap_value=bootstrap_values,
        bootstrap_discount=bootstrap_discounts,
        priority=priorities,
    )

    # calculate targets per step for unrolling loss function
    targets = (
        data.observation,
        data.target_policy_probs,
        data.value_prefix_target,
        data.bootstrap_discount,
        data.bootstrap_value,
        data.bootstrap_observation,
        data.reward,
        data.action,
    )
    (
        unroll_obs,
        policy_targets,
        value_prefix_targets,
        bootstrap_discounts,
        bootstrap_values,
        bootstrap_observations,
        reward_targets,
        unroll_actions,
        unroll_mask,
        terminal_mask,
    ) = collect_targets(
        targets,
        termination,  # real termination only (absorbing states)
        Config.loss_unroll_length,
        truncation=truncation,
    )

    data = data._replace(
        unroll_obs=unroll_obs,
        policy_targets=policy_targets,
        value_prefix_targets=value_prefix_targets,
        bootstrap_discounts=bootstrap_discounts,
        bootstrap_values=bootstrap_values,
        bootstrap_observations=bootstrap_observations,
        reward_targets=reward_targets,
        unroll_actions=unroll_actions,
        unroll_mask=unroll_mask,
        terminal_mask=terminal_mask,
    )
    return data, termination, truncation


# ### REANALYZE (Config.reanalyze), MuZero Reanalyze adapted to the stored GAE
# ### targets. The replay buffer holds one continuous time-major stream of the
# ### (per-device) envs: every insert (prefill, acting unrolls) and every FIFO
# ### roll moves a multiple of num_envs rows, and the actor continues from the
# ### last state of the previous unroll (requires num_resets_per_eval = 0).
# ### Hence rows [start, start + T * B) with start % B == 0 are a block [T, B]
# ### of consecutive transitions, and rows [start + T * B, start + (T + 1) * B)
# ### hold the states following the block (bootstrap). Reanalyzing a window
# ### re-runs the learned-model search on the stored observations with the
# ### current networks (no env state needed) and recomputes the policy targets,
# ### search values -> GAE value targets, unroll targets and priorities exactly
# ### like for freshly collected data (process_unroll), then writes them back.
def model_search(
    observations: jnp.ndarray,
    key: jnp.ndarray,
    forward: ForwardPass,
    representation_fn: BaseRepresentationFn,
    dynamics_fn: BaseDynamicsFn,
    dirichlet_fraction: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Learned-model search from observations with the same rng use as actor_step.

    Returns (search policy, root search value, prior value)."""
    _, _logits_rng, search_rng = jax.random.split(key, 3)
    root_embedding = representation_fn(observations)
    prior_logits, value = forward(root_embedding)
    policy_output = run_search(
        None,
        root_embedding,
        prior_logits,
        value,
        forward,
        representation_fn,
        dynamics_fn,
        None,
        search_rng,
        use_learned_model=True,
        dirichlet_fraction=dirichlet_fraction,
    )
    return (
        policy_output.action_weights,
        policy_output.search_tree.summary().value,
        value,
    )


def reanalyze_window(
    replay_buffer: replay_buffers.QueueBase,
    buffer_state: ReplayBufferState,
    start: jnp.ndarray,
    forward: ForwardPass,
    representation_fn: BaseRepresentationFn,
    dynamics_fn: BaseDynamicsFn,
    unroll_key: jnp.ndarray,
    bootstrap_key: jnp.ndarray,
    unroll_length: int,
    num_envs: int,
    dirichlet_fraction: float,
) -> tuple[ReplayBufferState, Metrics]:
    """Reanalyzes the stored rows [start, start + unroll_length * num_envs).

    The rng use mirrors acting (generate_unroll with unroll_key, bootstrap
    actor_step with bootstrap_key): with the acting params and keys, the stored
    rows of an acting unroll are reproduced exactly."""
    window_size = unroll_length * num_envs
    rows = replay_buffer.read_rows(buffer_state, start, window_size + num_envs)
    old = jax.tree_util.tree_map(
        lambda x: jnp.reshape(x[:window_size], (unroll_length, num_envs) + x.shape[1:]),
        rows,
    )
    bootstrap_observations = rows.observation[window_size:]

    def search_step(current_key, observations):
        current_key, next_key = jax.random.split(current_key)
        return next_key, model_search(
            observations,
            current_key,
            forward,
            representation_fn,
            dynamics_fn,
            dirichlet_fraction,
        )

    _, (policy, search_value, prior_value) = jax.lax.scan(
        search_step, unroll_key, old.observation
    )
    _, bootstrap_search_value, _ = model_search(
        bootstrap_observations,
        bootstrap_key,
        forward,
        representation_fn,
        dynamics_fn,
        dirichlet_fraction,
    )
    data = old._replace(
        target_policy_probs=policy,
        search_value=search_value,
        bootstrap_value=prior_value,  # prior values (overloaded, see actor_step)
    )
    data, _, _ = process_unroll(
        data, bootstrap_search_value, representation_fn, dynamics_fn
    )

    def k0_value_target(d):
        return jnp.mean(
            jnp.expand_dims(d.value_prefix_target, -1)
            + jnp.expand_dims(d.bootstrap_discount, -1) * d.bootstrap_value,
            axis=-1,
        )

    # continuity check of the stored stream: for non-terminal steps, the next
    # observation stored with row t must be the observation of row t + 1 (the
    # bootstrap rows for the last step); exactly 0 if the window is a block of
    # consecutive transitions
    following_obs = jnp.concatenate(
        [old.observation[1:], bootstrap_observations[None]], axis=0
    )
    obs_mismatch = jnp.any(
        following_obs != old.next_observation,
        axis=tuple(range(2, following_obs.ndim)),
    )
    not_done = old.discount  # discount = 1 - done (termination or truncation)
    metrics = {
        "reanalyze_stream_mismatch": jnp.sum(obs_mismatch * not_done)
        / jnp.maximum(jnp.sum(not_done), 1.0),
        # total variation between the new and the stored policy targets
        "reanalyze_policy_tv": jnp.mean(
            0.5 * jnp.sum(jnp.abs(policy - old.target_policy_probs), axis=-1)
        ),
        "reanalyze_value_target_change": jnp.mean(
            jnp.abs(k0_value_target(data) - k0_value_target(old))
        ),
        # in acting unrolls (training steps) before the newest data
        "reanalyze_window_age": (buffer_state.insert_position - start) / window_size,
    }
    data = jax.tree_util.tree_map(lambda x: jnp.reshape(x, (-1,) + x.shape[2:]), data)
    return replay_buffer.write_rows(buffer_state, start, data), metrics


def reanalyze_buffer(
    replay_buffer: replay_buffers.QueueBase,
    buffer_state: ReplayBufferState,
    key: jnp.ndarray,
    forward: ForwardPass,
    representation_fn: BaseRepresentationFn,
    dynamics_fn: BaseDynamicsFn,
    num_envs: int,
) -> tuple[ReplayBufferState, Metrics]:
    """Reanalyzes Config.reanalyze_windows_per_step uniformly drawn windows of
    unroll_length x num_envs stored transitions (each with a stored successor)."""
    window_size = Config.unroll_length * num_envs
    num_windows = (buffer_state.insert_position - num_envs) // window_size
    all_metrics = []
    for _ in range(Config.reanalyze_windows_per_step):
        key, key_window, unroll_key, bootstrap_key = jax.random.split(key, 4)
        window = jax.random.randint(key_window, (), 0, jnp.maximum(num_windows, 1))
        buffer_state, metrics = reanalyze_window(
            replay_buffer,
            buffer_state,
            window * window_size,
            forward,
            representation_fn,
            dynamics_fn,
            unroll_key,
            bootstrap_key,
            Config.unroll_length,
            num_envs,
            Config.reanalyze_dirichlet_fraction,
        )
        all_metrics.append(metrics)
    metrics = jax.tree_util.tree_map(lambda *x: jnp.mean(jnp.stack(x)), *all_metrics)
    return buffer_state, metrics


# ### END REANALYZE ##########################################################


# Categorical supports: configurable range and resolution of the categorical
# value / reward support in h-space (MuZero: 601 integer atoms, i.e. range
# +-300 with step 1, sized for Atari). num_atoms = 2 * round(max / step) + 1,
# atoms at i * step for i = -M..M. support_max=None -> integer support (step 1).
def num_support_atoms(support_max: float | None, support_step: float) -> int:
    if support_max is None:  # MuZero / Atari support: 601 integer atoms
        return 601
    return 2 * round(support_max / support_step) + 1


def value_support() -> tuple[int, float | None]:
    """(num_atoms, support_max) of the categorical value head."""
    return (
        num_support_atoms(Config.value_support_max, Config.value_support_step),
        Config.value_support_max,
    )


def reward_support() -> tuple[int, float | None]:
    """(num_atoms, support_max) of the categorical reward head."""
    return (
        num_support_atoms(Config.reward_support_max, Config.reward_support_step),
        Config.reward_support_max,
    )


def invertible_scalar_transformation(
    x: jnp.ndarray,
    num_atoms: int,
    support_max: float | None = None,
) -> jnp.ndarray:
    """Two-hot encoding of h(x) on the support (MuZero Appendix F)."""
    epsilon = 0.001
    sign = jnp.sign(x)
    x = sign * (jnp.sqrt(jnp.abs(x) + 1) - 1) + epsilon * x

    # remove the trailing singleton if present
    x = jnp.squeeze(x)  # now shape [...]
    M = num_atoms // 2
    # atom spacing (1.0 for the integer support)
    step = 1.0 if support_max is None else support_max / M
    centers = jnp.arange(-M, M + 1, dtype=x.dtype) * step  # shape (S,)
    # clip outliers in original array
    x = jnp.clip(x, -M * step, M * step)
    # compute 1 - |x - c| / step; this is positive only for the two neighbouring
    # atoms of x (two-hot encoding in h-space)
    w = 1.0 - jnp.abs(x[..., None] - centers) / step  # shape [..., S]
    # clip negatives to zero
    return jnp.clip(w, 0.0)


def inverse_scalar_transform(logits: jnp.ndarray):
    """Reference from MuZerp: Appendix F => Network Architecture
    & Appendix A : Proposition A.2 in https://arxiv.org/pdf/1805.11593.pdf (Page-11)
    """
    value_probs = jax.nn.softmax(logits, axis=-1)

    n = value_probs.shape[-1]
    k = (n - 1) // 2
    values = jnp.arange(-k, k + 1, dtype=jnp.float32)  # shape (2k+1,)

    # Reshape values to broadcast over batch dimensions
    # e.g., if prob_array has shape (batch1, batch2, ..., 2k+1)
    # we want values to have shape (1, 1, ..., 2k+1) with correct number of leading 1s
    broadcast_shape = (1,) * (value_probs.ndim - 1) + (n,)
    value_array = values.reshape(broadcast_shape)

    # Expected value
    value = (value_array * value_probs).sum(axis=-1, keepdims=True)

    epsilon = 0.001
    sign = jnp.sign(value)
    output = (
        (jnp.sqrt(1 + 4 * epsilon * (jnp.abs(value) + 1 + epsilon)) - 1) / (2 * epsilon)
    ) ** 2 - 1
    output = sign * output

    nan_part = jnp.isnan(output)
    output = jnp.where(nan_part, 0.0, output)
    output = jnp.where(jnp.abs(output) < epsilon, 0.0, output)
    return output


def scalar_transform(x: jnp.ndarray, eps: float = 1e-3) -> jnp.ndarray:
    # φ(x) in MuZero (Appendix F)
    return jnp.sign(x) * (jnp.sqrt(jnp.abs(x) + 1.0) - 1.0) + eps * x


def scalar_untransform(y: jnp.ndarray, eps: float = 1e-3) -> jnp.ndarray:
    # φ^{-1}(y)
    sign = jnp.sign(y)
    return sign * (
        ((jnp.sqrt(1.0 + 4.0 * eps * (jnp.abs(y) + 1.0 + eps)) - 1.0) / (2.0 * eps))
        ** 2
        - 1.0
    )


def logits_to_scalar_expectation(
    logits: jnp.ndarray,
    eps: float = 1e-3,
    support_max: float | None = None,
) -> jnp.ndarray:
    # Decoding matches the encoding (MuZero paper, Appendix F):
    # "the actual value and rewards are obtained by first computing their
    # expected value under their respective softmax distribution and
    # subsequently by inverting the scaling transformation", i.e.
    #     value = φ^{-1}( E_p[i] )      (expectation in φ-space)
    # This exactly inverts the two-hot encoding in
    # invertible_scalar_transformation (two-hot on φ(x) => E_p[i] = φ(x)).
    # (E_p[φ^{-1}(i)] would be biased between atoms and extremely sensitive to
    # tail mass on far atoms, φ^{-1}(300) ≈ 5.9e4.)
    probs = jax.nn.softmax(logits, axis=-1)
    n = logits.shape[-1]
    k = (n - 1) // 2
    # atom spacing (1.0 for the integer support)
    step = 1.0 if support_max is None else support_max / k
    support = jnp.arange(-k, k + 1, dtype=logits.dtype) * step  # in φ-space
    transformed_value = jnp.sum(probs * support, axis=-1, keepdims=True)  # E_p[i]
    value = scalar_untransform(transformed_value, eps=eps)  # φ^{-1}(E_p[i])
    return value


# Raw-space two-hot (Config.value_raw_space_twohot, DreamerV3-style): atoms
# are spaced evenly in h-space (same support as above) but the two-hot
# interpolation and the decoding happen in RAW space:
#   atoms a_i = h^-1(i * step),  target -> two-hot between neighbouring a_i
#   linear in raw value,  decoded value = sum_i p_i a_i.
# The mean of a mixture of two-hots is then the mean of the targets
# (unbiased under noisy targets), whereas MuZero's h-space version estimates
# h^-1(E[h(G)]) (Jensen bias towards smaller |V| for noisy targets).
def raw_space_atoms(num_atoms: int, support_max: float | None) -> jnp.ndarray:
    M = num_atoms // 2
    step = 1.0 if support_max is None else support_max / M
    return scalar_untransform(jnp.arange(-M, M + 1, dtype=jnp.float32) * step)


def raw_space_twohot(
    x: jnp.ndarray, num_atoms: int, support_max: float | None
) -> jnp.ndarray:
    atoms = raw_space_atoms(num_atoms, support_max)  # increasing, [S]
    x = jnp.clip(jnp.squeeze(x), atoms[0], atoms[-1])
    right_gap = jnp.concatenate([atoms[1:] - atoms[:-1], jnp.array([jnp.inf])])
    left_gap = jnp.concatenate([jnp.array([jnp.inf]), atoms[1:] - atoms[:-1]])
    d = x[..., None] - atoms  # [..., S]
    w = jnp.where(d >= 0, 1.0 - d / right_gap, 1.0 + d / left_gap)
    return jnp.clip(w, 0.0, 1.0)


def raw_space_expectation(
    logits: jnp.ndarray, support_max: float | None
) -> jnp.ndarray:
    atoms = raw_space_atoms(logits.shape[-1], support_max)
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.sum(probs * atoms, axis=-1, keepdims=True)


def decode_value_logits(logits: jnp.ndarray) -> jnp.ndarray:
    """Decoded scalar value of the categorical value head (per Config)."""
    if Config.value_raw_space_twohot:
        return raw_space_expectation(logits, value_support()[1])
    return logits_to_scalar_expectation(logits, support_max=value_support()[1])


def encode_value_targets(x: jnp.ndarray) -> jnp.ndarray:
    """Two-hot targets of the categorical value head (per Config)."""
    n_atoms, support_max = value_support()
    if Config.value_raw_space_twohot:
        return raw_space_twohot(x, n_atoms, support_max)
    return invertible_scalar_transformation(x, n_atoms, support_max=support_max)




def n_step_bootstrapped_targets(
    rewards: jnp.ndarray,
    discounts: jnp.ndarray,
    termination_discount: jnp.ndarray,
    observations: jnp.ndarray,
    values: jnp.ndarray,
    n: int = 5,
    gamma: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Computes n-step bootstrapped return targets over a sequence.

    Args:
        rewards: rewards at times [1, ..., T].
        discounts: discounts at times [1, ..., T].
        termination_discount: discount from termination at times [1, ..., T].
        observations: observation at time [1, ...., T].
        values: values at time [1, ...., T, T+1]. We don't need the first value.
        n: number of steps over which to accumulate reward before bootstrapping.

    Returns:
        estimated bootstrapped returns prefixes at times [0, ...., T-1]
        observation to bootstrap from at times [0, ...., T-1]
        values of bootstrap observations
        discount factor for bootstrap value at times [0, ...., T-1]
    """
    values = values[1:]
    chex.assert_type([rewards, discounts, values], float)
    chex.assert_equal_shape_prefix([rewards, discounts, values], 1)
    batch_shape = rewards.shape
    seq_len = batch_shape[0]

    # Shift bootstrap values by n and pad end of sequence with last value v_t[-1].
    pad_size = min(n - 1, seq_len)
    bootstrap_observations = jnp.concatenate(
        [observations[n - 1 :], jnp.array([observations[-1]] * pad_size)]
    )
    bootstrap_values = jnp.concatenate(
        [values[n - 1 :], jnp.array([values[-1]] * pad_size)]
    )

    # Pad sequences. Shape is now (T + n - 1, ...).
    rewards = jnp.concatenate([rewards, jnp.zeros((n - 1,) + batch_shape[1:])])
    # Padded steps past the end of the sequence have discount 1 (no time
    # passes there), not gamma, so the last n-1 steps of every unroll
    # bootstrap V(s_T) with gamma^(T-t).
    discounts = jnp.concatenate(
        [discounts * gamma, jnp.ones((n - 1,) + batch_shape[1:])]
    )

    value_prefix_targets = jax.lax.dynamic_slice_in_dim(rewards, n - 1, seq_len)
    bootstrap_discounts = jnp.concatenate(
        [termination_discount * gamma, jnp.ones((n - 1,) + batch_shape[1:])]
    )
    bootstrap_discounts = jax.lax.dynamic_slice_in_dim(
        bootstrap_discounts, n - 1, seq_len
    )

    def f(carry, unused_t):
        i, value_prefix_targets, bootstrap_discounts = carry
        i -= 1
        r_ = jax.lax.dynamic_slice_in_dim(rewards, i, seq_len)
        discount_ = jax.lax.dynamic_slice_in_dim(discounts, i, seq_len)
        value_prefix_targets = r_ + discount_ * value_prefix_targets
        bootstrap_discounts *= discount_
        return (i, value_prefix_targets, bootstrap_discounts), unused_t

    (_, value_prefix_targets, bootstrap_discounts), _ = jax.lax.scan(
        f, (n - 1, value_prefix_targets, bootstrap_discounts), (), length=n - 1
    )

    return (
        value_prefix_targets,
        bootstrap_observations,
        bootstrap_values,
        bootstrap_discounts,
    )


def compute_gae(
    rewards: jnp.ndarray,
    discounts: jnp.ndarray,
    termination_discount: jnp.ndarray,
    observations: jnp.ndarray,
    values: jnp.ndarray,
    lambda_: float = 1.0,
    discount: float = 0.99,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Calculates the Generalized Advantage Estimation (GAE).

    Args:
        rewards: A float32 tensor of shape [T, B] containing rewards generated by
            following the behaviour policy.
        discounts: discounts at times [1, ..., T].
        termination_discount: discount from termination at times [1, ..., T].
        observations: observation at time [1, ...., T].
        values: values at time [1, ...., T, T+1]. Final value is only used as bootstrap target
        lambda_: Mix between 1-step (lambda_=0) and n-step (lambda_=1). Defaults to
            lambda_=1.
        discount: TD discount.

    Returns:
        A float32 tensor of shape [T, B]. Can be used as target to
        train a baseline (V(x_t) - vs_t)^2.
        A float32 tensor of shape [T, B] of advantages.
    """

    termination = jnp.expand_dims(1 - termination_discount, -1)
    truncation = jnp.expand_dims((1 - discounts), -1) * (1 - termination)

    truncation_mask = 1 - truncation
    # Append bootstrapped value to get [v1, ..., v_t+1]
    values_t_plus_1 = values[1:]
    deltas = (
        jnp.expand_dims(rewards, -1)
        + discount * (1 - termination) * values_t_plus_1
        - values[:-1]
    )
    deltas *= truncation_mask

    acc = jnp.zeros_like(values[0])
    vs_minus_v_xs = []

    def compute_vs_minus_v_xs(carry, target_t):
        lambda_, acc = carry
        truncation_mask, delta, termination = target_t
        acc = delta + discount * (1 - termination) * truncation_mask * lambda_ * acc
        return (lambda_, acc), (acc)

    (_, _), (vs_minus_v_xs) = jax.lax.scan(
        compute_vs_minus_v_xs,
        (lambda_, acc),
        (truncation_mask, deltas, termination),
        length=int(truncation_mask.shape[0]),
        reverse=True,
    )
    # Add V(x_s) to get v_s.
    vs = jnp.add(vs_minus_v_xs, values[:-1])

    # vs_t_plus_1 = jnp.concatenate(
    #     [vs[1:], jnp.expand_dims(bootstrap_value, 0)], axis=0)
    # advantages = (rewards + discount *
    #                 (1 - termination) * vs_t_plus_1 - values) * truncation_mask
    return (
        jnp.zeros_like(rewards),
        jnp.zeros_like(observations),
        vs,
        jnp.ones_like(discounts),
    )


# The env wrapper sets done = 1 both on real termination and on truncation
# (time limit), and transitions store discount = 1 - done. Truncation must not
# be treated like termination (absorbing, no bootstrap), so the two are split.
def split_termination_truncation(
    discount: jnp.ndarray, truncation: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Returns (termination, truncation) flags from discount = 1 - done.

    termination: episode really ended (absorbing state, value 0 afterwards).
    truncation: episode was cut by the time limit (bootstrap, no absorbing state).
    """
    done = 1.0 - discount
    truncation = done * truncation  # truncation flag only counts on done steps
    termination = done * (1.0 - truncation)
    return termination, truncation


# Reward-aware PER: one-step reward prediction error of the learned model
# for stored transitions, |r_hat(repr(o_t), a_t) - r_t| (the quantity the
# reward loss trains at k=0). Used in the replay priorities so that rare goal
# transitions (reward 0 vs. -1 everywhere else) are sampled more often.
def reward_prediction_error(
    representation_fn: Callable,
    dynamics_fn: Callable,
    observations: jnp.ndarray,
    actions: jnp.ndarray,
    rewards: jnp.ndarray,
) -> jnp.ndarray:
    batch_shape = rewards.shape
    obs = jnp.reshape(observations, (-1,) + observations.shape[len(batch_shape) :])
    reward_pred, _ = dynamics_fn(
        representation_fn(obs), jnp.reshape(actions, (-1,)).astype(jnp.int32)
    )
    return jnp.reshape(jnp.abs(reward_pred - jnp.reshape(rewards, (-1,))), batch_shape)


def collect_targets(
    targets: tuple[
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
    ],
    done: jnp.ndarray,
    unroll_steps: int = 5,
    truncation: jnp.ndarray | None = None,
) -> tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Computing targets of shape [T, B, U, ...] from inputs of shape [T, B, ...]
    by slicing the time dimension T, i.e. U is a copy of T unroll_steps into
    the future.

    Args:
        targets: Target values which need to be collected.
        done: Array containing the done signals of the episodes.
        unroll_steps: Size of the new dimension to be created.

    Returns:
        The newly created targets for unrolling the loss function.
    """

    def create_time_sliced_array(array):
        """
        JIT-compatible function to create an array of shape [T, B, U, ...]
        by slicing the time dimension.

        Args:
            array (jnp.ndarray): Input array of shape [T, B, ...].

        Returns:
            jnp.ndarray: New array of shape [T, B, U, ...].
        """
        T = array.shape[0]  # time dimension

        # Create time indices dynamically inside JIT
        t_indices = jnp.arange(T)[:, None] + jnp.arange(unroll_steps)  # Shape [T, U]
        t_indices = jnp.minimum(t_indices, T - 1)  # Clip out-of-bounds

        # Gather slices using advanced indexing
        expanded_array = array[t_indices]  # Intermediate shape: [T, U, B, ...]

        # Reorder axes to [T, B, U, ...] (swap axis 1 and 2)
        expanded_array = jnp.transpose(
            expanded_array, (0, 2, 1) + tuple(range(3, expanded_array.ndim))
        )

        return expanded_array

    T, B = done.shape[:2]  # Extract time and batch dimensions

    # Ensure `done` has shape [T, B] for compatibility
    done = done[..., 0] if done.ndim == 3 else done  # Handle [T, B, 1] case

    # Compute time indices
    t_indices = jnp.arange(T)[:, None] + jnp.arange(unroll_steps)  # Shape [T, U]

    # Mask: 1 where within range, 0 where exceeding T
    mask = (t_indices < T).astype(jnp.float32)  # Shape [T, U]

    # Dynamically reshape mask to enable broadcasting
    broadcast_shape = (T, 1, unroll_steps) + (1,) * (
        done.ndim - 2
    )  # Keep other dimensions as 1
    mask = mask.reshape(broadcast_shape)  # Shape: [T, 1, U, ..., 1]

    # Expand mask to match full shape [T, B, U, ...]
    mask = jnp.broadcast_to(mask, (T, B, unroll_steps) + done.shape[2:])

    # Unroll steps after a truncation inside the window belong to the next
    # episode (auto-reset) and have no valid target -> mask them out of all
    # losses (instead of treating them as an absorbing state).
    # `done` passed in here is the real termination only.
    if truncation is not None:
        truncation = truncation[..., 0] if truncation.ndim == 3 else truncation
        is_trunc_in_window = create_time_sliced_array(truncation)  # [T, B, U]
        not_trunc_before = jnp.cumprod(
            jnp.concatenate(
                [
                    jnp.ones_like(is_trunc_in_window[:, :, :1]),
                    1.0 - is_trunc_in_window[:, :, :-1],
                ],
                axis=2,
            ),
            axis=2,
        )
        mask = mask * not_trunc_before


    is_terminal_flag_in_unroll_window = create_time_sliced_array(done)  # [T,B,U]
    is_not_terminal_flag_in_unroll_window = 1.0 - is_terminal_flag_in_unroll_window

    prepended_ones = jnp.ones_like(is_not_terminal_flag_in_unroll_window[:, :, :1])
    flags_for_cumprod = jnp.concatenate(
        [prepended_ones, is_not_terminal_flag_in_unroll_window[:, :, :-1]], axis=2
    )
    propagated_not_terminal_mask = jnp.cumprod(flags_for_cumprod, axis=2)  # [T, B, U]
    # mask = mask * propagated_not_terminal_mask

    # Shape [T, B, ...] --> [T, B, U, ...]
    (
        unroll_obs,
        target_policy_probs,
        value_prefix_target,
        bootstrap_discount,
        bootstrap_value,
        bootstrap_obs,
        reward,
        action,
    ) = jax.tree_util.tree_map(create_time_sliced_array, targets)

    # post terminal states
    reward = reward * propagated_not_terminal_mask

    value_prefix_target = value_prefix_target * propagated_not_terminal_mask
    bootstrap_discount = bootstrap_discount * propagated_not_terminal_mask

    # absorbing states: repeat the terminal observation per trajectory (per T, B)

    # `is_terminal_flag_in_unroll_window` : [T, B, U] (0/1 floats)
    # `unroll_obs` : [T, B, U, obs_dim]

    # Convert terminal flags to boolean per [T,B,U]
    term_flags = is_terminal_flag_in_unroll_window != 0

    # cumsum along U to identify first terminal and positions at/after it
    cumsum_term = jnp.cumsum(term_flags, axis=2)  # [T, B, U], integers 0,1,2...
    any_after_first = cumsum_term >= 1  # [T, B, U], True at and after first done
    first_term_pos_mask = (
        cumsum_term == 1
    ) & term_flags  # True only at the first terminal position (if any)

    # Select terminal observation per [T,B] by masking (this creates at most one nonzero per [T,B])
    # Multiply expands mask to obs dim; sum over U picks the single terminal obs (or zeros if none)
    terminal_obs = jnp.sum(
        unroll_obs * first_term_pos_mask[..., None], axis=2, keepdims=True
    )  # [T, B, 1, obs_dim]

    # Broadcast terminal_obs to full U axis
    terminal_obs_bcast = jnp.broadcast_to(
        terminal_obs, unroll_obs.shape
    )  # [T, B, U, obs_dim]

    # Replace observations at-and-after the terminal with the terminal observation (per T,B)
    unroll_obs = jnp.where(any_after_first[..., None], terminal_obs_bcast, unroll_obs)

    return (
        unroll_obs,
        target_policy_probs,
        value_prefix_target,
        bootstrap_discount,
        bootstrap_value,
        bootstrap_obs,
        reward,
        action,
        mask,
        propagated_not_terminal_mask,
    )


def quantile_regression_loss(
    values: jnp.ndarray,
    targets: jnp.ndarray,
    kappa: float,
    num_atoms: int,
) -> jnp.ndarray:
    """Quantile regression loss from "Distributional Reinforcement Learning with Quantile
    Regression" - Dabney et. al, 2017".

    Args:
        values: Predicted values for each quantile.
        targets: Target values for each quantile.
        kappa: Huber loss cutoff.
        num_atoms: Number of buckets for the value function distribution.

    Returns:
        The computed value loss.
    """
    # Input `u' of Eq. 9.
    bellman_errors = jnp.expand_dims(targets, -2) - jnp.expand_dims(values, -1)

    # Eq. 9 of paper.
    huber_loss = (jnp.abs(bellman_errors) <= kappa).astype(
        jnp.float32
    ) * 0.5 * bellman_errors**2 + (jnp.abs(bellman_errors) > kappa).astype(
        jnp.float32
    ) * kappa * (jnp.abs(bellman_errors) - 0.5 * kappa)

    tau_hat = (
        jnp.arange(num_atoms, dtype=jnp.float32) + 0.5
    ) / num_atoms  # Quantile midpoints.  See Lemma 2 of paper.
    # expand tau_hat to shape of bellman errors
    tau_hat = jnp.expand_dims(tau_hat, (0, -1))

    # Eq. 10 of paper.
    tau_bellman_diff = jnp.abs(tau_hat - (bellman_errors < 0).astype(jnp.float32))
    quantile_huber_loss = tau_bellman_diff * huber_loss
    # Sum over tau dimension, average over target value dimension.
    loss = jnp.sum(jnp.mean(quantile_huber_loss, 2), 1)
    return loss


def mse_value_loss(values: jnp.ndarray, targets: jnp.ndarray) -> jnp.ndarray:
    """MSE loss for value function.

    Args:
        values: Predicted values for each quantile.
        targets: Target values for each quantile.

    Returns:
        The computed value loss.
    """
    v_error = jax.lax.stop_gradient(targets) - values
    return jnp.squeeze(v_error * v_error * 0.5)


def compute_muzero_loss(
    params: AZNetworkParams | AtariAZNetworkParams,
    normalizer_params: Any,
    data: MuZeroTransition,
    rng: jnp.ndarray,
    az_network: AZNetworks | AtariAZNetworks,
    value_loss_fn: Callable[[Any], jnp.ndarray],
    num_unroll_steps: int = 5,
    vf_cost: float = 0.5,
    l2_coef: float = 1e-4,
    shared_feature_extractor: bool = False,
    per_importance_sampling: bool = True,
) -> tuple[jnp.ndarray, Mapping[str, jnp.ndarray]]:
    """Computes Alphazero loss .

    Args:
        params: Network parameters.
        normalizer_params: Parameters of the normalizer.
        data: Transition that with leading dimension [B, T]. extra fields required
            are ['state_extras']['truncation'] ['policy_extras']['raw_action']
            ['policy_extras']['log_prob']
        rng: Random key
        az_network: networks.
        vf_cost: Value loss coefficient.
        l2_coef: L2 penalty coefficient.
        shared_feature_extractor: Whether networks use a shared feature extractor.

    Returns:
        A tuple (loss, metrics)
    """
    policy_apply = az_network.policy_network.apply
    value_apply = az_network.value_network.apply
    representation_apply = az_network.representation_network.apply
    dynamics_apply = az_network.dynamics_network.apply

    hidden = data.observation
    if shared_feature_extractor:
        feature_extractor_apply = az_network.feature_extractor.apply
        hidden = feature_extractor_apply(
            normalizer_params, params.feature_extractor, data.observation
        )

    hidden = representation_apply(normalizer_params, params.representation, hidden)

    # Collapse diagnostics: is the representation input-dependent? Metrics
    # only (stop_gradient), computed on the root embeddings of this batch.
    #   repr_pairwise_cosine  mean cosine between embeddings of DIFFERENT
    #                         states; -> 1 when all embeddings are the same
    #   repr_feature_std      per-feature std across the batch, averaged over
    #                         features; -> 0 when collapsed
    #   repr_layernorm_gain   mean |LayerNorm scale| of the representation
    #                         network (L2 can pull it to 0 -> constant output)
    h_sg = jax.lax.stop_gradient(hidden)
    h_unit = h_sg / jnp.maximum(jnp.linalg.norm(h_sg, axis=-1, keepdims=True), 1e-8)
    n_batch = h_unit.shape[0]
    cos_matrix = h_unit @ h_unit.T
    repr_pairwise_cosine = (jnp.sum(cos_matrix) - jnp.trace(cos_matrix)) / (
        n_batch * (n_batch - 1)
    )
    repr_feature_std = jnp.mean(jnp.std(h_sg, axis=0))
    layernorm_scales = [
        jnp.abs(leaf).ravel()
        for path, leaf in jax.tree_util.tree_flatten_with_path(params.representation)[0]
        if "LayerNorm" in jax.tree_util.keystr(path)
        and "scale" in jax.tree_util.keystr(path)
    ]
    repr_layernorm_gain = (
        jnp.mean(jax.lax.stop_gradient(jnp.concatenate(layernorm_scales)))
        if layernorm_scales
        else jnp.array(jnp.nan)
    )

    # scan loss over K unroll steps of dynamics model
    # MuZero gradient scaling (Config.dynamics_gradient_scale), MuZero pseudocode (train_network / update_weights):
    #   for action in actions:
    #       ..., hidden_state = network.recurrent_inference(hidden_state, action)
    #       hidden_state = scale_gradient(hidden_state, 0.5)
    # i.e. the representation output (k=0) enters the first dynamics call
    # unscaled; every later recurrent hidden state is scaled before it enters
    # the next dynamics call. The heads always see the unscaled hidden state.
    # Forward values are unchanged, only gradients are scaled.
    def scale_gradient(x: jnp.ndarray, scale: jnp.ndarray) -> jnp.ndarray:
        return x * scale + jax.lax.stop_gradient(x) * (1.0 - scale)

    def unroll_loss(
        carry: tuple[jnp.ndarray, jnp.ndarray],
        targets_actions_mask: Any,
    ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], Any]:
        # carry = (hidden state, gradient scale for the dynamics input)
        hidden_states, dynamics_input_grad_scale = carry
        (
            observations,
            policy_targets,
            value_targets,
            reward_targets,
            actions,
            term_mask,
        ) = targets_actions_mask
        value_prefix_target, bootstrap_discount, bootstrap_value, _bootstrap_obs = (
            value_targets
        )

        target_hidden = representation_apply(
            normalizer_params, params.representation, observations
        )

        policy_logits = policy_apply(jnp.zeros(1), params.policy, hidden_states)
        baseline = value_apply(jnp.zeros(1), params.value, hidden_states)
        model_reward, n_hidden_state = dynamics_apply(
            jnp.zeros(1),
            params.dynamics,
            scale_gradient(hidden_states, dynamics_input_grad_scale),
            actions,
        )

        # policy loss
        policy_loss = -jnp.sum(
            jax.lax.stop_gradient(policy_targets) * (jax.nn.log_softmax(policy_logits)),
            axis=-1,
        )

        # Value function loss
        # Value targets are the stored targets computed in training_step from
        # the MCTS search values (GAE(lambda) returns when use_gae=True, as in
        # alphazero.py). NOTE: recomputing the bootstrap value from the online
        # value network at loss time (no target network, no search improvement)
        # made training oscillate and collapse.
        vs = (
            jnp.expand_dims(value_prefix_target, -1)
            + jnp.expand_dims(bootstrap_discount, -1) * bootstrap_value
        )
        chex.assert_shape(vs, (Config.replay_buffer_batch_size, Config.num_atoms))
        chex.assert_shape(term_mask, (Config.replay_buffer_batch_size,))
        vs = vs * term_mask.reshape((term_mask.shape[0],) + (1,) * (vs.ndim - 1))
        chex.assert_shape(vs, (Config.replay_buffer_batch_size, Config.num_atoms))

        # value bias diagnostic (metrics only): decoded value prediction minus
        # its (scalar) value target, per sample. Scalar MSE head -> ~0 on
        # average; MuZero's h-space categorical head is expected to be biased
        # towards smaller |V| for noisy targets (Jensen).
        value_pred_scalar = (
            decode_value_logits(baseline) if Config.categorical_value else baseline
        )
        # compare quantile means (identical for 1 atom)
        value_error = jax.lax.stop_gradient(
            jnp.mean(value_pred_scalar, axis=-1) - jnp.mean(vs, axis=-1)
        )

        # value head (see Config): categorical cross-entropy, quantile Huber
        # loss or MSE
        if Config.categorical_value:
            n_value_atoms, _ = value_support()
            # two-hot in h-space (MuZero) or raw space (DreamerV3)
            vs = encode_value_targets(vs)
            chex.assert_shape(vs, (Config.replay_buffer_batch_size, n_value_atoms))
            chex.assert_shape(
                baseline, (Config.replay_buffer_batch_size, n_value_atoms)
            )
            v_losses = -jnp.sum(
                jax.lax.stop_gradient(vs) * (jax.nn.log_softmax(baseline)), axis=-1
            )
        elif Config.num_atoms > 1:
            # quantile regression (Config.num_atoms > 1): value head outputs num_atoms quantiles of the return; targets
            # are the per-quantile GAE returns over the stored (quantile)
            # search values; quantile Huber loss (Dabney et al. 2017, as in
            # alphazero.py / AlphaTensor). The search uses the quantile mean
            # (mctx_dist qtransforms average over the atom axis).
            chex.assert_shape(
                baseline, (Config.replay_buffer_batch_size, Config.num_atoms)
            )
            v_losses = quantile_regression_loss(
                baseline,
                jax.lax.stop_gradient(vs),
                kappa=Config.qr_kappa,
                num_atoms=Config.num_atoms,
            )
        else:
            chex.assert_shape(baseline, (Config.replay_buffer_batch_size, 1))
            v_losses = mse_value_loss(baseline, jax.lax.stop_gradient(vs))

        # (PER importance weights are applied to all losses after the unroll)
        v_loss = vf_cost * v_losses
        chex.assert_shape(v_loss, (Config.replay_buffer_batch_size,))

        # dynamics (reward) function loss
        n_reward_atoms, reward_support_max = reward_support()
        reward_targets = invertible_scalar_transformation(
            reward_targets, n_reward_atoms, support_max=reward_support_max
        )  # categorical reward loss, see MuZero paper
        dynamics_loss = -jnp.sum(
            jax.lax.stop_gradient(reward_targets) * (jax.nn.log_softmax(model_reward)),
            axis=-1,
        )
        # consistency loss
        consistency_loss = -optax.cosine_similarity(
            hidden_states, jax.lax.stop_gradient(target_hidden)
        )

        # all later dynamics inputs get the configured gradient scale
        next_grad_scale = jnp.full_like(
            dynamics_input_grad_scale, Config.dynamics_gradient_scale
        )
        return (n_hidden_state, next_grad_scale), (
            policy_loss,
            v_loss,
            dynamics_loss,
            consistency_loss,
            value_error,
        )

    chex.assert_shape(
        data.bootstrap_values,
        (Config.replay_buffer_batch_size, Config.loss_unroll_length, Config.num_atoms),
    )

    targets = (
        data.unroll_obs,
        data.policy_targets,
        (
            data.value_prefix_targets,
            data.bootstrap_discounts,
            data.bootstrap_values,
            data.bootstrap_observations,
        ),
        data.reward_targets,
        data.unroll_actions,
        data.terminal_mask,
    )
    # swap batch and unroll axes
    targets = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), targets)

    _, (policy_loss, v_loss, dynamics_loss, consistency_loss, value_error) = (
        jax.lax.scan(
            unroll_loss,
            # first dynamics call (on the representation output) is unscaled
            (hidden, jnp.ones((), dtype=hidden.dtype)),
            targets,
            length=num_unroll_steps,
        )
    )

    # l2 penalty: only on weight matrices (flax "kernel" params), not on biases
    # and LayerNorm scale/bias (standard AdamW practice). L2 on the LayerNorm
    # gain pulls it towards 0, which makes the embedding input-independent ->
    # representation collapse when the task signal is weak.
    l2_leaves = [
        w
        for path, w in jax.tree_util.tree_flatten_with_path(params)[0]
        if "'kernel'" in jax.tree_util.keystr(path)
    ]
    l2_penalty = l2_coef * 0.5 * sum(jnp.sum(jnp.square(w)) for w in l2_leaves)

    unroll_mask = jnp.swapaxes(data.unroll_mask, 0, 1)
    terminal_mask = jnp.swapaxes(data.terminal_mask, 0, 1)
    chex.assert_shape(
        unroll_mask, (Config.loss_unroll_length, Config.replay_buffer_batch_size)
    )
    chex.assert_shape(
        terminal_mask, (Config.loss_unroll_length, Config.replay_buffer_batch_size)
    )
    chex.assert_shape(
        v_loss, (Config.loss_unroll_length, Config.replay_buffer_batch_size)
    )
    chex.assert_shape(
        policy_loss, (Config.loss_unroll_length, Config.replay_buffer_batch_size)
    )
    chex.assert_shape(
        dynamics_loss, (Config.loss_unroll_length, Config.replay_buffer_batch_size)
    )
    mask = unroll_mask * terminal_mask

    # MuZero per-step loss weights. MuZero pseudocode: prediction at k=0 (initial inference) has gradient
    # scale 1, each of the K recurrent steps 1/K. Weights are normalised to
    # sum to 1 (k=0: 0.5, each k>=1: 0.5/K) to keep the loss scale.
    # Applied to policy and value losses. The reward (dynamics) loss stays
    # uniform: here every reward prediction already comes from a recurrent
    # step (dynamics_apply), i.e. all have weight 1/K in MuZero.
    num_steps = policy_loss.shape[0]
    if num_steps > 1:
        step_weights = jnp.concatenate(
            [jnp.ones(1), jnp.full((num_steps - 1,), 1.0 / (num_steps - 1))]
        )
    else:
        step_weights = jnp.ones(num_steps)
    step_weights = (step_weights / jnp.sum(step_weights))[:, None]  # [U, 1]

    def weighted_masked_mean(loss, loss_mask, weights):
        w = weights * loss_mask
        return jnp.sum(jnp.where(w > 0, loss * w, 0.0)) / jnp.maximum(jnp.sum(w), 1e-8)

    # per-k diagnostics (unweighted masked means), comparable across runs
    def masked_mean(loss, loss_mask):
        return jnp.sum(jnp.where(loss_mask > 0, loss, 0.0)) / jnp.maximum(
            jnp.sum(loss_mask), 1.0
        )

    unroll_diagnostics = {
        "policy_loss_k0": masked_mean(policy_loss[:1], mask[:1]),
        "policy_loss_k1plus": masked_mean(policy_loss[1:], mask[1:]),
        "value_loss_k0": masked_mean(v_loss[:1], unroll_mask[:1]),
        "value_loss_k1plus": masked_mean(v_loss[1:], unroll_mask[1:]),
        # mean signed / absolute error of the decoded
        # value vs its target (unweighted; batch is PER-sampled if alpha > 0)
        "value_bias_k0": masked_mean(value_error[:1], unroll_mask[:1]),
        "value_bias_k1plus": masked_mean(value_error[1:], unroll_mask[1:]),
        "value_abs_err_k0": masked_mean(jnp.abs(value_error[:1]), unroll_mask[:1]),
    }

    # PER: scale every per-sample loss term (policy, value, reward,
    # consistency; all unroll steps) by the sample's importance-sampling
    # weight, as MuZero / EfficientZero scale the whole loss. The per-k
    # diagnostics above stay unweighted. With per_alpha = 0 all weights are 1.
    if per_importance_sampling:
        chex.assert_shape(data.weight, (Config.replay_buffer_batch_size,))
        is_weight = data.weight[None, :]  # [1, B], broadcast over unroll steps
        policy_loss = policy_loss * is_weight
        v_loss = v_loss * is_weight
        dynamics_loss = dynamics_loss * is_weight
        consistency_loss = consistency_loss * is_weight

    # consistency loss on recurrent steps only. At k=0 the
    # predicted and target embedding are identical (-cos = -1, zero gradient),
    # so including k=0 would only dilute the coefficient.
    consistency_loss_k1plus = masked_mean(consistency_loss[1:], mask[1:])

    consistency_loss = jnp.mean(consistency_loss, where=mask)
    policy_loss = weighted_masked_mean(policy_loss, mask, step_weights)
    v_loss = weighted_masked_mean(v_loss, unroll_mask, step_weights)
    dynamics_loss = jnp.mean(dynamics_loss, where=unroll_mask)
    total_loss = policy_loss + v_loss + dynamics_loss + l2_penalty
    # consistency loss (Config.consistency_loss_coef):
    # -cos(predicted embedding at k, stop_grad(representation(real obs at k))),
    # k >= 1, masked after terminals. Gradient flows into dynamics (and via
    # the unroll into the representation), not into the target branch.
    total_loss = total_loss + Config.consistency_loss_coef * consistency_loss_k1plus

    metrics = {
        "total_loss": total_loss,
        "policy_loss": policy_loss,
        "value_loss": v_loss,
        "dynamics_loss": dynamics_loss,
        "consistency_loss": consistency_loss,
        "l2_penalty": l2_penalty,
        **unroll_diagnostics,
        "consistency_loss_k1plus": consistency_loss_k1plus,
        # collapse diagnostics
        "repr_pairwise_cosine": repr_pairwise_cosine,
        "repr_feature_std": repr_feature_std,
        "repr_layernorm_gain": repr_layernorm_gain,
    }

    return total_loss, metrics


def main(_):
    start_time = time.time()

    run_name = f"Exp_{Config.experiment_name}__{Config.env_id}__{Config.seed}__{int(time.time())}"

    if Config.write_logs_to_file:
        from absl import flags

        flags.FLAGS.alsologtostderr = True
        log_path = f"./training_logs/az/{run_name}"
        if not os.path.exists(log_path):
            os.makedirs(log_path)
        logging.get_absl_handler().use_absl_log_file("logs", log_path)

    logging.get_absl_handler().setFormatter(None)

    # jax set up devices
    process_count = jax.process_count()
    process_id = jax.process_index()
    local_device_count = jax.local_device_count()
    local_devices_to_use = local_device_count
    device_count = local_devices_to_use * process_count
    assert Config.num_envs % device_count == 0

    if Config.min_replay_size >= Config.total_timesteps:
        raise ValueError(
            "No training will happen because min_replay_size >= total_timesteps"
        )

    if Config.max_replay_size is None:
        max_replay_size = Config.total_timesteps
    else:
        max_replay_size = Config.max_replay_size

    env_steps_per_actor_step = Config.action_repeat * Config.num_envs
    num_prefill_actor_steps = np.ceil(
        Config.min_replay_size / (env_steps_per_actor_step)
    )
    num_prefill_env_steps = num_prefill_actor_steps * env_steps_per_actor_step
    assert Config.total_timesteps - num_prefill_env_steps >= 0

    # The number of environment steps executed for every training step.
    env_step_per_training_step = Config.unroll_length * Config.num_envs
    num_training_steps = np.ceil(
        Config.total_timesteps / env_step_per_training_step
    ).astype(int)
    num_evals_after_init = max(
        np.floor(num_training_steps / Config.eval_every).astype(int), 1
    )
    num_training_steps_per_epoch = np.ceil(
        (Config.total_timesteps - num_prefill_env_steps)
        / (
            num_evals_after_init
            * env_step_per_training_step
            * max(Config.num_resets_per_eval, 1)
        )
    ).astype(int)

    # log hyperparameters
    logging.info("|param: value|")
    for key, value in vars(Config).items():
        if not key.startswith("__"):
            logging.info(f"|{key}:  {value}|")

    random.seed(Config.seed)
    np.random.seed(Config.seed)
    # handle / split random keys
    key = jax.random.PRNGKey(Config.seed)
    global_key, local_key = jax.random.split(key)
    del key
    local_key = jax.random.fold_in(local_key, process_id)
    local_key, rb_key, key_envs, eval_key = jax.random.split(local_key, 4)
    # key_networks should be global, so that networks are initialized the same
    # way for different processes.
    key_policy, key_value, key_representation, key_dynamics, key_feature_extractor = (
        jax.random.split(global_key, 5)
    )
    del global_key

    # create env
    is_atari = is_atari_env(Config.env_id)
    environment, env_params = gymnax.make(Config.env_id)
    discrete_action_space = has_discrete_action_space(environment, env_params)
    if not discrete_action_space:
        raise NotImplementedError(
            "Currently only discrete action spaces are supported."
        )
    environment = GymnaxToBraxWrapper(environment)
    # ### PARTIAL OBSERVABILITY / MEMORY: applied below the Episode / AutoReset
    # ### wrappers, so auto-resets reset the history; the true-env search
    # ### (model_rollout_env) and the evaluators use the same wrapped env
    if Config.observation_indices is not None:
        environment = ObservationSubsetWrapper(environment, Config.observation_indices)
    if (
        Config.representation_type == "gru"
        and Config.history_length < 2
        and not Config.rnn_carry_state
    ):
        raise ValueError("representation_type 'gru' requires history_length > 1")
    if Config.rnn_carry_state:
        if Config.representation_type != "gru":
            raise ValueError("rnn_carry_state requires representation_type 'gru'")
        if not Config.learned_dynamics_search or Config.planning_diagnostics:
            # the true-env search and the diagnostics compute embeddings of env
            # states without the agent's recurrent state
            raise ValueError(
                "rnn_carry_state requires learned_dynamics_search = True and "
                "planning_diagnostics = False"
            )
    use_history = Config.history_length > 1 or Config.representation_type == "gru"
    if use_history:
        environment = HistoryWrapper(
            environment,
            Config.history_length,
            num_actions=environment.action_size(),
            include_actions=Config.history_actions,
        )
    if Config.rnn_carry_state:
        environment = RecurrentStateSlotWrapper(environment, Config.rnn_hidden_size)

    env = wrap_for_training(
        environment,
        episode_length=Config.episode_length,
        action_repeat=Config.action_repeat,
    )
    model_rollout_env = VmapWrapper(environment)

    reset_fn = jax.jit(jax.vmap(env.reset))
    key_envs = jax.random.split(key_envs, Config.num_envs // process_count)
    key_envs = jnp.reshape(key_envs, (local_devices_to_use, -1) + key_envs.shape[1:])
    env_state = reset_fn(key_envs)

    action_size = env.action_size()

    if is_atari:
        observation_shape = env_state.obs.shape[-3:]
    else:
        observation_shape = env_state.obs.shape[-1:]
    window_size = observation_shape[-1]
    if Config.rnn_carry_state:
        # ### CARRIED GRU STATE: stored observation = [GRU state, frames]
        observation_shape = (Config.rnn_hidden_size + window_size,)

    # intialize replay buffer
    dummy_obs = jnp.zeros(
        observation_shape,
    )
    dummy_transition = (
        MuZeroTransition(  # pytype: disable=wrong-arg-types  # jax-ndarray
            observation=dummy_obs,
            real_obs=dummy_obs,
            action=0.0,
            reward=0.0,
            discount=0.0,
            next_observation=dummy_obs,
            target_policy_probs=jnp.zeros((action_size,)),
            search_value=jnp.zeros(Config.num_atoms),
            value_prefix_target=0.0,
            bootstrap_observation=dummy_obs,
            bootstrap_value=jnp.zeros(Config.num_atoms),
            bootstrap_discount=0.0,
            extras={
                # episode step counter (for episode-length diagnostics)
                "state_extras": {"truncation": 0.0, "steps": 0.0},
                "policy_extras": {
                    "prior_log_prob": 0.0,
                    "raw_action": 0.0,
                    # search diagnostics
                    "search_entropy": 0.0,
                    "prior_entropy": 0.0,
                    "root_q_spread": 0.0,
                },
            },
            priority=0.0,
            weight=0.0,
            unroll_obs=jnp.zeros((Config.loss_unroll_length,) + observation_shape),
            policy_targets=jnp.zeros(
                (
                    Config.loss_unroll_length,
                    action_size,
                )
            ),
            value_prefix_targets=jnp.zeros(Config.loss_unroll_length),
            bootstrap_discounts=jnp.zeros(Config.loss_unroll_length),
            bootstrap_values=jnp.zeros((Config.loss_unroll_length, Config.num_atoms)),
            bootstrap_observations=jnp.zeros(
                (Config.loss_unroll_length,) + observation_shape
            ),
            reward_targets=jnp.zeros(Config.loss_unroll_length),
            unroll_actions=jnp.zeros(Config.loss_unroll_length),
            unroll_mask=jnp.zeros(Config.loss_unroll_length),
            terminal_mask=jnp.zeros(Config.loss_unroll_length),
        )
    )

    if Config.per_alpha > -1:
        replay_buffer = replay_buffers.PrioritizedSamplingQueue(
            max_replay_size=max_replay_size // device_count,
            dummy_data_sample=dummy_transition,
            sample_batch_size=Config.replay_buffer_batch_size
            * Config.num_minibatches
            // device_count,
            # beta = 1 in the buffer when annealing (the annealed beta is applied to the sampled weights in training_step)
            per_importance_sampling_beta=(
                1.0 if Config.per_beta_anneal else Config.per_importance_sampling_beta
            ),
        )
    else:
        replay_buffer = replay_buffers.UniformSamplingQueue(
            max_replay_size=max_replay_size // device_count,
            dummy_data_sample=dummy_transition,
            sample_batch_size=Config.replay_buffer_batch_size
            * Config.num_minibatches
            // device_count,
        )

    # Normalize moved from env to network
    normalize = lambda x, y: x
    if Config.normalize_observations:
        normalize = running_statistics.normalize
        if use_history:
            # ### HISTORY NORMALIZATION: normalize only the observation entries
            # ### of each frame; the action one-hot, the valid flag (rarely 0,
            # ### so its running std is tiny) and the stored GRU state stay raw
            frame_size = window_size // Config.history_length
            obs_dim = frame_size - 1 - (action_size if Config.history_actions else 0)
            frame_mask = jnp.arange(frame_size) < obs_dim
            norm_mask = jnp.tile(frame_mask, Config.history_length)
            if Config.rnn_carry_state:
                norm_mask = jnp.concatenate(
                    [jnp.zeros(Config.rnn_hidden_size, bool), norm_mask]
                )

            def normalize(x, normalizer_params):
                return jnp.where(
                    norm_mask, running_statistics.normalize(x, normalizer_params), x
                )

    az_network = make_az_networks(
        observation_size=observation_shape,  # NOTE only works with flattened observation space
        embedding_size=Config.embedding_size,
        action_size=action_size,  # flatten action size for nested spaces
        num_atoms=Config.num_atoms,
        preprocess_observation_fn=normalize,
        policy_hidden_layer_sizes=Config.policy_hidden_layer_sizes,
        value_hidden_layer_sizes=Config.value_hidden_layer_sizes,
        representation_hidden_layer_sizes=Config.representation_hidden_layer_sizes,
        reward_hidden_layer_sizes=Config.reward_hidden_layer_sizes,
        nstate_hidden_layer_sizes=Config.nstate_hidden_layer_sizes,
        activation=Config.activation,
        sqash_distribution=Config.squash_distribution,
        discrete_policy=discrete_action_space,
        shared_feature_extractor=is_atari,
        feature_extractor_dense_hidden_layer_sizes=Config.atari_dense_layer_sizes,
    )
    make_forward = make_forward_fn(az_network)
    make_forward = partial(make_forward, use_feature_extractor=is_atari)
    make_representation = make_representation_fn(az_network)
    make_dynamics = make_dynamics_fn(az_network)

    # optax schedules count OPTIMIZER UPDATES, not env steps (a 1M-step run has
    # only ~68k updates): epochs x training steps per epoch x update_epochs x
    # minibatches.
    total_optimizer_updates = int(
        num_evals_after_init
        * num_training_steps_per_epoch
        * max(Config.num_resets_per_eval, 1)
        * Config.update_epochs
        * Config.num_minibatches
    )
    logging.info(f"lr schedule: {total_optimizer_updates} optimizer updates in total")

    # create optimizer
    # late lr decay (Config.late_lr_decay): constant lr for the first
    # lr_decay_start_frac of the optimizer updates, then linear decay to 1%
    # over the rest. Takes precedence over anneal_lr.
    if Config.late_lr_decay:
        decay_start = int(Config.lr_decay_start_frac * total_optimizer_updates)
        learning_rate = optax.join_schedules(
            [
                optax.constant_schedule(Config.learning_rate),
                optax.linear_schedule(
                    Config.learning_rate,
                    Config.learning_rate * 0.01,
                    transition_steps=max(total_optimizer_updates - decay_start, 1),
                ),
            ],
            boundaries=[decay_start],
        )
        logging.info(
            f"late lr decay: constant until update {decay_start}, then linear to "
            f"{Config.learning_rate * 0.01} at update {total_optimizer_updates}"
        )
    elif Config.anneal_lr:
        learning_rate = optax.linear_schedule(
            Config.learning_rate,
            Config.learning_rate * 0.01,
            transition_steps=total_optimizer_updates,
        )
    else:
        learning_rate = Config.learning_rate
    optimizer = optax.chain(
        optax.clip_by_global_norm(Config.max_grad_norm),
        optax.adam(learning_rate),
    )

    if Config.num_atoms > 1:
        value_loss_fn = partial(
            quantile_regression_loss, kappa=Config.qr_kappa, num_atoms=Config.num_atoms
        )
    elif Config.num_atoms == 1:
        value_loss_fn = mse_value_loss
    else:
        raise ValueError("num_atoms must be a positive integer.")

    if Config.reanalyze:
        # see reanalyze_window: windows of the buffer must be continuous
        # trajectory blocks and reanalyze searches the learned model only
        if not Config.learned_dynamics_search:
            raise ValueError("reanalyze requires learned_dynamics_search = True")
        if Config.num_resets_per_eval > 0:
            raise ValueError("reanalyze requires num_resets_per_eval = 0")
        if (max_replay_size // device_count) % (Config.num_envs // device_count):
            raise ValueError("reanalyze requires max_replay_size % num_envs == 0")

    # create loss function via functools.partial
    loss_fn = partial(
        compute_muzero_loss,
        az_network=az_network,
        value_loss_fn=value_loss_fn,
        num_unroll_steps=Config.loss_unroll_length,
        vf_cost=Config.vf_cost,
        l2_coef=Config.l2_coef,
        shared_feature_extractor=is_atari,
        per_importance_sampling=Config.per_importance_sampling,
    )

    def loss_and_pgrad(
        loss_fn: Callable[..., float],
        pmap_axis_name: str | None,
        has_aux: bool = False,
    ):
        g = jax.value_and_grad(loss_fn, has_aux=has_aux)

        def h(*args, **kwargs):
            value, grad = g(*args, **kwargs)
            return value, jax.lax.pmean(grad, axis_name=pmap_axis_name)

        return g if pmap_axis_name is None else h

    def gradient_update_fn(
        loss_fn: Callable[..., float],
        optimizer: optax.GradientTransformation,
        pmap_axis_name: str | None,
        has_aux: bool = False,
    ):
        """Wrapper of the loss function that apply gradient updates.

        Args:
            loss_fn: The loss function.
            optimizer: The optimizer to apply gradients.
            pmap_axis_name: If relevant, the name of the pmap axis to synchronize
            gradients.
            has_aux: Whether the loss_fn has auxiliary data.

        Returns:
            A function that takes the same argument as the loss function plus the
            optimizer state. The output of this function is the loss, the new parameter,
            and the new optimizer state.
        """
        loss_and_pgrad_fn = loss_and_pgrad(
            loss_fn, pmap_axis_name=pmap_axis_name, has_aux=has_aux
        )

        def f(*args, optimizer_state):
            value, grads = loss_and_pgrad_fn(*args)
            # gradient norm diagnostics: norms BEFORE clipping (metrics
            # only). grad_clip_frac = fraction of updates where the global
            # norm exceeds max_grad_norm, i.e. clip_by_global_norm rescales
            # the gradients of ALL networks by max_grad_norm / grad_norm.
            if has_aux:
                loss, metrics = value
                grad_norm = optax.global_norm(grads)
                metrics = {
                    **metrics,
                    "grad_norm": grad_norm,
                    "grad_clip_frac": (grad_norm > Config.max_grad_norm).astype(
                        jnp.float32
                    ),
                    "grad_norm_policy": optax.global_norm(grads.policy),
                    "grad_norm_value": optax.global_norm(grads.value),
                    "grad_norm_representation": optax.global_norm(grads.representation),
                    "grad_norm_dynamics": optax.global_norm(grads.dynamics),
                }
                value = (loss, metrics)
            params_update, optimizer_state = optimizer.update(grads, optimizer_state)
            params = optax.apply_updates(args[0], params_update)
            return value, params, optimizer_state

        return f

    gradient_update_fn = gradient_update_fn(
        loss_fn, optimizer, pmap_axis_name=_PMAP_AXIS_NAME, has_aux=True
    )

    # minibatch training step
    def minibatch_step(
        carry,
        data: MuZeroTransition,
        normalizer_params: running_statistics.RunningStatisticsState,
    ):
        optimizer_state, params, key = carry
        key, key_loss = jax.random.split(key)
        (_, metrics), params, optimizer_state = gradient_update_fn(
            params, normalizer_params, data, key_loss, optimizer_state=optimizer_state
        )

        return (optimizer_state, params, key), metrics

    # sgd step
    def sgd_step(
        carry,
        unused_t,
        data: MuZeroTransition,
        normalizer_params: running_statistics.RunningStatisticsState,
    ):
        optimizer_state, params, key = carry
        key, key_perm, key_grad = jax.random.split(key, 3)

        def convert_data(x: jnp.ndarray):
            x = jax.random.permutation(
                key_perm, x
            )  # TODO unnecessary: data already randomly sampled from buffer
            x = jnp.reshape(x, (Config.num_minibatches, -1) + x.shape[1:])
            return x

        shuffled_data = jax.tree_util.tree_map(convert_data, data)
        (optimizer_state, params, _), metrics = jax.lax.scan(
            partial(minibatch_step, normalizer_params=normalizer_params),
            (optimizer_state, params, key_grad),
            shuffled_data,
            length=Config.num_minibatches,
        )
        return (optimizer_state, params, key), metrics

    def training_step(
        carry: tuple[TrainingState, State, ReplayBufferState, jnp.ndarray], unused_t
    ) -> tuple[tuple[TrainingState, State, ReplayBufferState, jnp.ndarray], Metrics]:
        training_state, state, buffer_state, key = carry
        key_sgd, key_generate_unroll, key_bootstrap, reanalyze_key, new_key = (
            jax.random.split(key, 5)
        )

        forward_fn = make_forward(
            (
                jnp.zeros(1),
                training_state.params.policy,
                training_state.params.value,
                training_state.params.feature_extractor,
            )
        )

        representation_fn = make_representation(
            (training_state.normalizer_params, training_state.params.representation)
        )
        dynamics_fn = make_dynamics((jnp.zeros(1), training_state.params.dynamics))

        state, data = generate_unroll(
            env,
            model_rollout_env,
            state,
            forward_fn,
            representation_fn,
            dynamics_fn,
            key_generate_unroll,
            Config.unroll_length,
            deterministic_actions=False,
            extra_fields=("truncation", "steps"),  # GOAL DIAGNOSTIC: + steps
        )

        # additional search at final step for bootstrap values
        _, transition = actor_step(
            env,
            model_rollout_env,
            state,
            forward_fn,
            representation_fn,
            dynamics_fn,
            key_bootstrap,
            deterministic_actions=False,
            extra_fields=("truncation", "steps"),  # GOAL DIAGNOSTIC: + steps
        )

        assert data.discount.shape[0] == Config.unroll_length

        data, termination, truncation = process_unroll(
            data, transition.search_value, representation_fn, dynamics_fn
        )

        # search diagnostics from this unroll (acting time)
        search_diagnostics = {
            "search_entropy": jnp.mean(data.extras["policy_extras"]["search_entropy"]),
            "search_prior_entropy": jnp.mean(
                data.extras["policy_extras"]["prior_entropy"]
            ),
            "search_root_q_spread": jnp.mean(
                data.extras["policy_extras"]["root_q_spread"]
            ),
            # goal terminations / time limits in the freshly
            # collected training unroll (ratios derived per epoch, see
            # training_epoch_with_timing)
            "train_goals": jnp.sum(termination),
            "train_timeouts": jnp.sum(truncation),
            # sum of lengths of the episodes that ended in this unroll (the
            # wrapper's step counter at the done step is the episode length)
            "train_episode_length_sum": jnp.sum(
                (termination + truncation) * data.extras["state_extras"]["steps"]
            ),
        }

        # Have leading dimensions (batch_size * num_minibatches, unroll_length)
        # data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 1, 2), data)
        data = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1,) + x.shape[2:]), data
        )
        # assert data.discount.shape[1:] == (Config.unroll_length,)
        assert data.discount.shape[0] == Config.unroll_length * Config.num_envs
        chex.assert_shape(
            data.observation,
            [Config.unroll_length * Config.num_envs] + list(observation_shape),
        )

        buffer_state = replay_buffer.insert(buffer_state, data)

        # Update normalization params and normalize observations.
        normalizer_params = running_statistics.update(
            training_state.normalizer_params,
            data.observation,
            pmap_axis_name=_PMAP_AXIS_NAME,
        )

        # reanalyze stored windows with the acting networks of this step
        if Config.reanalyze:
            buffer_state, reanalyze_metrics = reanalyze_buffer(
                replay_buffer,
                buffer_state,
                reanalyze_key,
                forward_fn,
                representation_fn,
                dynamics_fn,
                num_envs=state.obs.shape[0],
            )
            search_diagnostics.update(reanalyze_metrics)

        # sampling from replay buffer
        buffer_state, data = replay_buffer.sample(buffer_state)

        # fraction of goal transitions (real termination at
        # k=0) in the sampled training batch = the goal signal the nets see
        sampled_termination, _ = split_termination_truncation(
            data.discount, data.extras["state_extras"]["truncation"]
        )
        search_diagnostics["train_batch_goal_frac"] = jnp.mean(sampled_termination)

        # PER: anneal the importance-sampling exponent beta from
        # per_beta_start to per_beta_end over training. The buffer returns
        # weights for beta = 1 normalised by the batch max; raising them to the
        # power beta gives exactly the batch-max-normalised weights for beta.
        if Config.per_beta_anneal:
            beta_progress = jnp.clip(
                (training_state.env_steps - num_prefill_env_steps)
                / (Config.total_timesteps - num_prefill_env_steps),
                0.0,
                1.0,
            )
            per_beta = Config.per_beta_start + beta_progress * (
                Config.per_beta_end - Config.per_beta_start
            )
            data = data._replace(weight=data.weight**per_beta)
            search_diagnostics["per_beta"] = per_beta

        (optimizer_state, params, _), metrics = jax.lax.scan(
            partial(sgd_step, data=data, normalizer_params=normalizer_params),
            (training_state.optimizer_state, training_state.params, key_sgd),
            (),
            length=Config.update_epochs,
        )

        new_training_state = TrainingState(
            optimizer_state=optimizer_state,
            params=params,
            normalizer_params=normalizer_params,
            env_steps=training_state.env_steps + env_step_per_training_step,
        )

        # update replay priorities
        targets = (
            jnp.expand_dims(data.value_prefix_target, -1)
            + jnp.expand_dims(data.bootstrap_discount, -1) * data.bootstrap_value
        )
        hidden = representation_fn(data.observation)
        values = forward_fn(hidden)[1]
        priorities = replay_priorities(
            targets, values, data, representation_fn, dynamics_fn
        )
        buffer_state = replay_buffer.set_priorities(
            buffer_state, jnp.squeeze(priorities)
        )

        metrics["buffer_current_size"] = replay_buffer.size(buffer_state)
        # log the lr used in this training step (the optimizer count = number
        # of updates done so far)
        if callable(learning_rate):
            updates_done = (
                (training_state.env_steps - num_prefill_env_steps)
                / env_step_per_training_step
                * Config.update_epochs
                * Config.num_minibatches
            )
            metrics["learning_rate"] = learning_rate(updates_done)
        metrics.update(search_diagnostics)
        return (new_training_state, state, buffer_state, new_key), metrics

    def training_epoch(
        training_state: TrainingState,
        state: State,
        buffer_state: ReplayBufferState,
        key: jnp.ndarray,
    ) -> tuple[TrainingState, State, ReplayBufferState, Metrics]:
        (training_state, state, buffer_state, _), loss_metrics = jax.lax.scan(
            training_step,
            (training_state, state, buffer_state, key),
            (),
            length=num_training_steps_per_epoch,
        )
        loss_metrics = jax.tree_util.tree_map(jnp.mean, loss_metrics)
        return training_state, state, buffer_state, loss_metrics

    training_epoch = jax.pmap(training_epoch, axis_name=_PMAP_AXIS_NAME)

    # Note that this is NOT a pure jittable method.
    def training_epoch_with_timing(
        training_state: TrainingState,
        env_state: State,
        buffer_state: ReplayBufferState,
        key: jnp.ndarray,
    ) -> tuple[TrainingState, State, ReplayBufferState, Metrics]:
        nonlocal training_walltime
        t = time.time()
        training_state, env_state = _strip_weak_type(
            (training_state, env_state)
        )  # TODO also needed for replay buffer?
        (training_state, env_state, buffer_state, metrics) = training_epoch(
            training_state, env_state, buffer_state, key
        )
        training_state, env_state, metrics = _strip_weak_type(
            (training_state, env_state, metrics)
        )

        metrics = jax.tree_util.tree_map(jnp.mean, metrics)
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)

        epoch_training_time = time.time() - t
        training_walltime += epoch_training_time
        sps = (
            num_training_steps_per_epoch
            * env_step_per_training_step
            * max(Config.num_resets_per_eval, 1)
        ) / epoch_training_time
        current_step = int(_unpmap(training_state.env_steps))
        metrics = {
            "training/total_env_steps": current_step,
            "training/sps": np.round(sps),
            "training/walltime": np.round(training_walltime),
            "training/epoch_training_time": np.round(epoch_training_time),
            **{f"training/{name}": float(value) for name, value in metrics.items()},
        }
        # goal diagnostics: ratios of epoch sums (means of per-step counts), so
        # training steps without any finished episode do not bias them
        if "training/train_goals" in metrics:
            episode_ends = (
                metrics["training/train_goals"] + metrics["training/train_timeouts"]
            )
            episode_length_sum = metrics.pop("training/train_episode_length_sum")
            metrics["training/train_goal_frac"] = (
                metrics["training/train_goals"] / episode_ends
                if episode_ends > 0
                else 0.0
            )
            metrics["training/train_episode_length"] = (
                episode_length_sum / episode_ends if episode_ends > 0 else float("nan")
            )
        return (
            training_state,
            env_state,
            buffer_state,
            metrics,
        )  # pytype: disable=bad-return-type  # py311-upgrade

    def prefill_replay_buffer(
        training_state: TrainingState,
        env_state: State,
        buffer_state: ReplayBufferState,
        key: jnp.ndarray,
    ) -> tuple[TrainingState, State, ReplayBufferState, jnp.ndarray]:

        key_generate_unroll, key_bootstrap, new_key = jax.random.split(key, 3)

        # TODO
        forward_fn = make_forward(
            (
                jnp.zeros(1),
                training_state.params.policy,
                training_state.params.value,
                training_state.params.feature_extractor,
            )
        )

        representation_fn = make_representation(
            (training_state.normalizer_params, training_state.params.representation)
        )
        dynamics_fn = make_dynamics((jnp.zeros(1), training_state.params.dynamics))

        env_state, data = generate_unroll(
            env,
            model_rollout_env,
            env_state,
            forward_fn,
            representation_fn,
            dynamics_fn,
            key_generate_unroll,
            num_prefill_actor_steps,
            deterministic_actions=False,
            extra_fields=("truncation", "steps"),  # GOAL DIAGNOSTIC: + steps
        )

        # additional search at final step for bootstrap values
        _, transition = actor_step(
            env,
            model_rollout_env,
            env_state,
            forward_fn,
            representation_fn,
            dynamics_fn,
            key_bootstrap,
            deterministic_actions=False,
            extra_fields=("truncation", "steps"),  # GOAL DIAGNOSTIC: + steps
        )

        assert data.discount.shape[0] == num_prefill_actor_steps

        data, _, _ = process_unroll(
            data, transition.search_value, representation_fn, dynamics_fn
        )

        # Have leading dimensions (batch_size * num_minibatches, unroll_length)
        # data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 1, 2), data)
        data = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1,) + x.shape[2:]), data
        )
        # assert data.discount.shape[1:] == (Config.unroll_length,)
        assert (
            data.discount.shape[0] == num_prefill_actor_steps * env_steps_per_actor_step
        )
        chex.assert_shape(
            data.discount,
            [
                num_prefill_actor_steps * env_steps_per_actor_step,
            ],
        )
        chex.assert_shape(
            data.observation,
            [num_prefill_actor_steps * env_steps_per_actor_step]
            + list(observation_shape),
        )

        # TODO BUFFER probably reshaping / flattening data needed
        # NOTE we might want to keep the current structure nonetheless to keep episodes intact
        # following muzeros further training stuff (re-analyze etc.)

        buffer_state = replay_buffer.insert(buffer_state, data)

        normalizer_params = running_statistics.update(
            training_state.normalizer_params,
            data.observation,
            pmap_axis_name=_PMAP_AXIS_NAME,
        )

        new_training_state = training_state.replace(
            normalizer_params=normalizer_params,
            env_steps=training_state.env_steps
            + num_prefill_actor_steps * env_steps_per_actor_step,
        )
        return new_training_state, env_state, buffer_state, new_key

    prefill_replay_buffer = jax.pmap(prefill_replay_buffer, axis_name=_PMAP_AXIS_NAME)

    # initialize params & training state
    if is_atari:
        init_params = AtariAZNetworkParams(
            feature_extractor=az_network.feature_extractor.init(key_feature_extractor),
            policy=az_network.policy_network.init(key_policy),
            value=az_network.value_network.init(key_value),
        )
    else:
        init_params = AZNetworkParams(
            feature_extractor=jnp.zeros(1),
            policy=az_network.policy_network.init(key_policy),
            value=az_network.value_network.init(key_value),
            representation=az_network.representation_network.init(key_representation),
            dynamics=az_network.dynamics_network.init(key_dynamics),
        )
    training_state = TrainingState(  # pytype: disable=wrong-arg-types  # jax-ndarray
        optimizer_state=optimizer.init(
            init_params
        ),  # pytype: disable=wrong-arg-types  # numpy-scalars
        params=init_params,
        normalizer_params=running_statistics.init_state(jnp.zeros(observation_shape)),
        env_steps=0,
    )
    training_state = jax.device_put_replicated(
        training_state, jax.local_devices()[:local_devices_to_use]
    )

    # Replay buffer init
    buffer_state = jax.pmap(replay_buffer.init)(
        jax.random.split(rb_key, local_devices_to_use)
    )

    # create eval env
    eval_env = wrap_for_training(
        environment,
        episode_length=Config.episode_length,
        action_repeat=Config.action_repeat,
    )

    # eval/*: most visited root action, no root Dirichlet noise (MuZero)
    evaluator = Evaluator(
        eval_env,
        model_rollout_env,
        make_forward,
        make_representation,
        make_dynamics,
        num_eval_envs=Config.num_eval_envs,
        episode_length=Config.episode_length,
        action_repeat=Config.action_repeat,
        key=eval_key,
        deterministic_eval=Config.deterministic_eval,
        visit_count_actions=True,
    )

    # optional eval_argmax_q/*: argmax Q over visited root actions, with root
    # noise. Same eval_key -> both evaluators play the same start states.
    evaluator_argmax_q = None
    if Config.eval_argmax_q:
        evaluator_argmax_q = Evaluator(
            eval_env,
            model_rollout_env,
            make_forward,
            make_representation,
            make_dynamics,
            num_eval_envs=Config.num_eval_envs,
            episode_length=Config.episode_length,
            action_repeat=Config.action_repeat,
            key=eval_key,
            deterministic_eval=Config.deterministic_eval,
            visit_count_actions=False,
        )

    # planning diagnostics: model search vs true-environment search (eval only)
    planning_diagnostics = None
    if Config.planning_diagnostics:
        planning_diagnostics = PlanningDiagnostics(
            eval_env,
            model_rollout_env,
            make_forward,
            make_representation,
            make_dynamics,
            num_envs=Config.num_eval_envs,
            episode_length=Config.episode_length,
            key=jax.random.fold_in(eval_key, 1),
        )

    def run_evaluations(policy_params):
        metrics = evaluator.run_evaluation(policy_params, training_metrics={})
        if evaluator_argmax_q is not None:
            argmax_q_metrics = evaluator_argmax_q.run_evaluation(
                policy_params, training_metrics={}
            )
            metrics.update(
                {
                    k.replace("eval/", "eval_argmax_q/", 1): v
                    for k, v in argmax_q_metrics.items()
                    if k.startswith("eval/")
                }
            )
        if planning_diagnostics is not None:
            metrics.update(planning_diagnostics.run(policy_params))
        return metrics

    # Run initial eval
    metrics = {}
    if process_id == 0 and eval_env:
        metrics = run_evaluations(
            _unpmap(
                (
                    training_state.normalizer_params,
                    training_state.params.policy,
                    training_state.params.value,
                    training_state.params.feature_extractor,
                    training_state.params.representation,
                    training_state.params.dynamics,
                )
            ),
        )
        logging.info(metrics)

    # prefill replay buffer
    start_prefill = time.time()
    logging.info("prefilling replay buffer")
    if num_prefill_actor_steps > 0:
        prefill_key, local_key = jax.random.split(local_key)
        prefill_keys = jax.random.split(prefill_key, local_devices_to_use)
        training_state, env_state, buffer_state, _ = prefill_replay_buffer(
            training_state, env_state, buffer_state, prefill_keys
        )

    replay_size = (
        jnp.sum(jax.vmap(replay_buffer.size)(buffer_state)) * jax.process_count()
    )
    logging.info(
        "replay size after prefill %s, took %s",
        replay_size,
        time.time() - start_prefill,
    )
    assert replay_size >= Config.min_replay_size

    # initialize metrics
    training_walltime = 0
    scores = []

    for it in range(num_evals_after_init):
        logging.info("starting iteration %s %s", it, time.time() - start_time)

        for _ in range(max(Config.num_resets_per_eval, 1)):
            # optimization
            epoch_key, local_key = jax.random.split(local_key)
            epoch_keys = jax.random.split(epoch_key, local_devices_to_use)
            (training_state, env_state, buffer_state, training_metrics) = (
                training_epoch_with_timing(
                    training_state, env_state, buffer_state, epoch_keys
                )
            )

            logging.info(training_metrics)
            current_step = int(_unpmap(training_state.env_steps))

            key_envs = jax.vmap(
                lambda x, s: jax.random.split(x[0], s), in_axes=(0, None)
            )(key_envs, key_envs.shape[1])
            # TODO: move extra reset logic to the AutoResetWrapper.
            env_state = (
                reset_fn(key_envs) if Config.num_resets_per_eval > 0 else env_state
            )

        if process_id == 0:
            # Run evals.
            metrics = run_evaluations(
                _unpmap(
                    (
                        training_state.normalizer_params,
                        training_state.params.policy,
                        training_state.params.value,
                        training_state.params.feature_extractor,
                        training_state.params.representation,
                        training_state.params.dynamics,
                    )
                ),
            )

            # record scores
            scores.append(
                (
                    current_step,
                    metrics["eval/episode_reward"],
                    metrics["eval/episode_reward_std"],
                    metrics["eval/avg_episode_length"],
                )
            )

            logging.info(metrics)

    # END OF TRAINING

    logging.info("TRAINING END: training duration: %s", time.time() - start_time)

    # save scores
    run_dir = os.path.join("experiments", run_name)
    if Config.save_scores:
        if not os.path.exists(run_dir):
            os.makedirs(run_dir)
        with open(os.path.join(run_dir, "scores.pkl"), "wb") as f:
            pickle.dump(scores, f)


    total_steps = current_step
    assert total_steps >= Config.total_timesteps


if __name__ == "__main__":
    app.run(main)
