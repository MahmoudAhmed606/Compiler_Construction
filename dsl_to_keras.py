import numpy as np
import gymnasium as gym
from Project_DSL import run as run_dsl
import tensorflow as tf
import textwrap

import textwrap
from Project_DSL import run as run_dsl

def generate_model_from_DSL():
    dsl_text = textwrap.dedent("""
    Dense(units=128, activation='relu', input_shape=[4]) -> Dense(units=2, activation='softmax')
    compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    """).strip()
    ast_node, error = run_dsl("example.dsl", dsl_text)
    if error:
        print(error.as_string())
        return None
    return ast_node

def _parse_primitive(v):
    if v is None:
        return None
    if isinstance(v, (int, float, bool, tuple)):
        return v
    if isinstance(v, list):
        return [_parse_primitive(x) for x in v]
    if isinstance(v, str):
        s = v.strip().strip('"\'')
        if s.lower() in ("true", "false"):
            return s.lower() == "true"
        if s.isdigit() or (s.startswith('-') and s[1:].isdigit()):
            return int(s)
        try:
            if '.' in s:
                return float(s)
        except:
            pass
        return s
    return v

def build_keras_model_from_ast(model_node):
    layer_map = {
        "Dense": tf.keras.layers.Dense,
        "Conv2D": tf.keras.layers.Conv2D,
        "LSTM": tf.keras.layers.LSTM,
        "GRU": tf.keras.layers.GRU,
        "Dropout": tf.keras.layers.Dropout,
        "BatchNormalization": tf.keras.layers.BatchNormalization,
        "Flatten": tf.keras.layers.Flatten,
        "MaxPooling2D": tf.keras.layers.MaxPooling2D,
    }
    if not model_node.layers:
        raise ValueError("AST has no layers.")
    seq = tf.keras.Sequential()
    compile_cfg = model_node.compile_config or {}
    first_raw = model_node.layers[0].parameters or {}
    first_params = {k: _parse_primitive(v) for k,v in (first_raw or {}).items()}
    injected_shape = None
    if "input_shape" in first_params:
        injected_shape = first_params["input_shape"]
        del first_params["input_shape"]
        model_node.layers[0].parameters = first_params
    elif "input_shape" in compile_cfg:
        injected_shape = compile_cfg["input_shape"]
    if injected_shape is not None:
        seq.add(tf.keras.layers.InputLayer(shape=tuple(injected_shape)))
    for L in model_node.layers:
        layerClass = layer_map.get(L.layer_type)
        if layerClass is None:
            raise ValueError(f"Unknown layer type: {L.layer_type}")
        params = {k: _parse_primitive(v) for k,v in (L.parameters or {}).items()}
        if "activation" in params and isinstance(params["activation"], str):
            params["activation"] = params["activation"].strip().strip('"\'')
        seq.add(layerClass(**params))
    opt = compile_cfg.get("optimizer", "adam")
    loss = compile_cfg.get("loss", "categorical_crossentropy")
    metrics = compile_cfg.get("metrics", ["accuracy"])
    seq.compile(optimizer=opt, loss=loss, metrics=metrics)
    try:
        if not seq.built:
            if injected_shape is not None:
                seq.build((None,) + tuple(injected_shape))
            else:
                try:
                    seq.build((None, 784))
                except:
                    try:
                        seq.build((None, 28, 28, 1))
                    except:
                        print("Warning: unable to auto-build; shapes may show '?'")
    except Exception as e:
        print("Build warning:", e)
    return seq

ENV_NAME = "CartPole-v1"
env = gym.make(ENV_NAME)
state_shape = env.observation_space.shape
action_space = env.action_space.n

def choose_action(state, keras_model):
    state = np.expand_dims(state, axis=0)
    action_probs = keras_model.predict(state, verbose=0)
    action = np.argmax(action_probs[0])
    return action

def run_episodes(num_episodes=5, max_steps=500):
    model_node = generate_model_from_DSL()
    if model_node is None:
        print("Failed to generate model from DSL.")
        return
    keras_model = build_keras_model_from_ast(model_node)
    for episode in range(num_episodes):
        state, info = env.reset()
        done = False
        total_reward = 0
        steps = 0
        while not done and steps < max_steps:
            action = choose_action(state, keras_model)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            state = next_state
            steps += 1
        print(f"Episode {episode+1}: Total Reward = {total_reward}")

if __name__ == "__main__":
    run_episodes(num_episodes=5)
