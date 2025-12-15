import numpy as np
import gymnasium as gym
import tensorflow as tf
from Project_DSL import run as run_dsl
from dsl_to_keras import build_keras_model_from_ast

def generate_model_from_DSL():
    dsl_text = "Dense(units=128, activation='relu', input_shape=[4]) -> Dense(units=2, activation='softmax')\ncompile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])"
    ast_node, error = run_dsl("example.dsl", dsl_text)
    if error:
        print(error.as_string())
        return None
    return ast_node

ENV_NAME = "CartPole-v1"
env = gym.make(ENV_NAME)
state_shape = env.observation_space.shape
action_space = env.action_space.n

def choose_action(state, keras_model):
    state = np.expand_dims(state, axis=0)
    action_probs = keras_model(state, training=False).numpy()[0]
    action = np.random.choice(len(action_probs), p=action_probs)
    return action, action_probs

def train_policy_gradient(num_episodes=200, gamma=0.99):
    model_node = generate_model_from_DSL()
    if model_node is None:
        return
    model = build_keras_model_from_ast(model_node)
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

    for episode in range(num_episodes):
        state, info = env.reset()
        states, actions, rewards = [], [], []
        done = False
        total_reward = 0

        while not done:
            action, probs = choose_action(state, model)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            state = next_state
            total_reward += reward

        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = np.array(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        with tf.GradientTape() as tape:
            logits = model(np.array(states), training=True)
            action_masks = tf.one_hot(actions, action_space)
            log_probs = tf.reduce_sum(action_masks * tf.math.log(logits + 1e-8), axis=1)
            loss = -tf.reduce_mean(log_probs * returns)

        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        if (episode + 1) % 10 == 0:
            print(f"Episode {episode+1}: Total Reward = {total_reward}")

    model.save("trained_model.keras")
    print("Model saved to trained_model.keras")

if __name__ == "__main__":
    train_policy_gradient(num_episodes=200)
