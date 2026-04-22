# Image Colorization Using GANs - Clean Code Extract

import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cv2
import os
import re
import time
import json
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.layers import (Input, Dense, Reshape, Conv2D, Dropout, 
                                      multiply, Dot, Concatenate, subtract, 
                                      ZeroPadding2D, BatchNormalization, 
                                      LeakyReLU, Flatten, Conv2DTranspose)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from keras import backend as K
from sklearn.utils import shuffle
from keras.preprocessing.image import img_to_array

# ==================== CONFIG ====================
SIZE = 256
LAMBDA = 100
EPOCHS = 50
BATCH_SIZE = 64

# ==================== HELPER FUNCTIONS ====================
def sorted_alphanumeric(data):
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)]
    return sorted(data, key=alphanum_key)

def downsample(filters, size, apply_batchnorm=True):
    result = tf.keras.Sequential()
    result.add(tf.keras.layers.Conv2D(filters, size, strides=2, padding='same',
                                      kernel_initializer='he_normal', use_bias=False))
    if apply_batchnorm:
        result.add(tf.keras.layers.BatchNormalization())
    result.add(tf.keras.layers.LeakyReLU())
    return result

def upsample(filters, size, apply_dropout=False):
    result = tf.keras.Sequential()
    result.add(tf.keras.layers.Conv2DTranspose(filters, size, strides=2,
                                               padding='same',
                                               kernel_initializer='he_normal',
                                               use_bias=False))
    result.add(tf.keras.layers.BatchNormalization())
    if apply_dropout:
        result.add(tf.keras.layers.Dropout(0.5))
    result.add(tf.keras.layers.ReLU())
    return result

# ==================== MODEL ARCHITECTURE ====================
def Generator():
    inputs = tf.keras.layers.Input(shape=[256, 256, 3])
    
    down_stack = [
        downsample(64, 4, apply_batchnorm=False),
        downsample(128, 4),
        downsample(256, 4),
        downsample(512, 4),
        downsample(512, 4),
        downsample(512, 4),
        downsample(512, 4),
        downsample(512, 4),
    ]
    
    up_stack = [
        upsample(512, 4, apply_dropout=True),
        upsample(512, 4, apply_dropout=True),
        upsample(512, 4, apply_dropout=True),
        upsample(512, 4),
        upsample(256, 4),
        upsample(128, 4),
        upsample(64, 4),
    ]
    
    initializer = tf.random_normal_initializer(0., 0.02)
    last = tf.keras.layers.Conv2DTranspose(3, 4, strides=2, padding='same',
                                           kernel_initializer=initializer,
                                           activation='tanh')
    
    x = inputs
    skips = []
    for down in down_stack:
        x = down(x)
        skips.append(x)
    
    skips = reversed(skips[:-1])
    
    for up, skip in zip(up_stack, skips):
        x = up(x)
        x = tf.keras.layers.Concatenate()([x, skip])
    
    x = last(x)
    return tf.keras.Model(inputs=inputs, outputs=x)

def Discriminator():
    initializer = tf.random_normal_initializer(0., 0.02)
    
    inp = tf.keras.layers.Input(shape=[256, 256, 3], name='input_image')
    tar = tf.keras.layers.Input(shape=[256, 256, 3], name='target_image')
    
    x = tf.keras.layers.concatenate([inp, tar])
    
    down1 = downsample(64, 4, False)(x)
    down2 = downsample(128, 4)(down1)
    down3 = downsample(256, 4)(down2)
    
    zero_pad1 = tf.keras.layers.ZeroPadding2D()(down3)
    conv = tf.keras.layers.Conv2D(512, 4, strides=1, kernel_initializer=initializer,
                                  use_bias=False)(zero_pad1)
    batchnorm1 = tf.keras.layers.BatchNormalization()(conv)
    leaky_relu = tf.keras.layers.LeakyReLU()(batchnorm1)
    
    zero_pad2 = tf.keras.layers.ZeroPadding2D()(leaky_relu)
    last = tf.keras.layers.Conv2D(1, 4, strides=1, kernel_initializer=initializer)(zero_pad2)
    
    return tf.keras.Model(inputs=[inp, tar], outputs=last)

# ==================== LOSS FUNCTIONS ====================
loss_object = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def generator_loss(disc_generated_output, gen_output, target):
    gan_loss = loss_object(tf.ones_like(disc_generated_output), disc_generated_output)
    l1_loss = tf.reduce_mean(tf.abs(target - gen_output))
    total_gen_loss = gan_loss + (LAMBDA * l1_loss)
    return total_gen_loss, gan_loss, l1_loss

def discriminator_loss(disc_real_output, disc_generated_output):
    real_loss = loss_object(tf.ones_like(disc_real_output), disc_real_output)
    generated_loss = loss_object(tf.zeros_like(disc_generated_output), disc_generated_output)
    return real_loss + generated_loss

# ==================== TRAINING ====================
generator_optimizer = Adam(2e-4, beta_1=0.5)
discriminator_optimizer = Adam(2e-4, beta_1=0.5)

@tf.function
def train_step(input_image, target):
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        gen_output = generator(input_image, training=True)
        disc_real_output = discriminator([input_image, target], training=True)
        disc_generated_output = discriminator([input_image, gen_output], training=True)
        
        gen_total_loss, gen_gan_loss, gen_l1_loss = generator_loss(
            disc_generated_output, gen_output, target)
        disc_loss = discriminator_loss(disc_real_output, disc_generated_output)
    
    generator_gradients = gen_tape.gradient(gen_total_loss, generator.trainable_variables)
    discriminator_gradients = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
    
    generator_optimizer.apply_gradients(zip(generator_gradients, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(discriminator_gradients, discriminator.trainable_variables))
    
    return gen_total_loss, disc_loss

def fit(train_ds, epochs):
    gen_losses, disc_losses = [], []
    for epoch in range(epochs):
        start = time.time()
        print(f"Epoch: {epoch+1}/{epochs}")
        
        for n, (input_image, target) in train_ds.enumerate():
            g_loss, d_loss = train_step(input_image, target)
            gen_losses.append(g_loss.numpy())
            disc_losses.append(d_loss.numpy())
        
        print(f'Time taken for epoch {epoch+1}: {time.time()-start:.2f} sec\n')
    return gen_losses, disc_losses

# ==================== VISUALIZATION ====================
def plot_images(color_ds, gray_ds, n=4):
    example_color = next(iter(color_ds))
    example_gray = next(iter(gray_ds))
    
    for i in range(n):
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title('Color')
        plt.imshow(example_color[i])
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.title('Grayscale')
        plt.imshow(example_gray[i])
        plt.axis('off')
        plt.show()

def generate_images(model, test_input, tar):
    prediction = model(test_input, training=True)
    plt.figure(figsize=(15, 5))
    
    display_list = [test_input[0], tar[0], prediction[0]]
    titles = ['Input Image', 'Ground Truth', 'Predicted Image']
    
    for i in range(3):
        plt.subplot(1, 3, i+1)
        plt.title(titles[i])
        plt.imshow(tf.keras.preprocessing.image.array_to_img(display_list[i]))
        plt.axis('off')
    plt.show()

def plot_loss_history(gen_losses, disc_losses):
    plt.figure(figsize=(10, 4))
    plt.plot(gen_losses, label="Generator Loss")
    plt.plot(disc_losses, label="Discriminator Loss")
    plt.title("GAN Loss Values")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

# ==================== DATA LOADING ====================
def load_dataset(color_path, gray_path, size=256, limit=2000):
    color_img, gray_img = [], []
    
    for path, img_list in [(color_path, color_img), (gray_path, gray_img)]:
        files = sorted_alphanumeric(os.listdir(path))
        for i, fname in enumerate(tqdm(files)):
            if i >= limit: break
            img = cv2.imread(os.path.join(path, fname), 1)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (size, size))
            img = img.astype('float32') / 255.0
            img_list.append(img_to_array(img))
    
    return np.array(color_img), np.array(gray_img)

def create_datasets(color_data, gray_data, batch_size=64, train_split=2000):
    train_color = tf.data.Dataset.from_tensor_slices(color_data[:train_split]).batch(batch_size)
    train_gray = tf.data.Dataset.from_tensor_slices(gray_data[:train_split]).batch(batch_size)
    test_color = tf.data.Dataset.from_tensor_slices(color_data[train_split:]).batch(8)
    test_gray = tf.data.Dataset.from_tensor_slices(gray_data[train_split:]).batch(8)
    return train_gray, train_color, test_gray, test_color

# ==================== MODEL SAVING/LOADING ====================
def save_model(generator, discriminator, gen_path='modelGen.h5', disc_path='modelDis.h5'):
    generator.save_weights(gen_path)
    discriminator.save_weights(disc_path)
    
    with open('modelGenerator.json', 'w') as f:
        f.write(generator.to_json())
    with open('modelDiscriminator.json', 'w') as f:
        f.write(discriminator.to_json())
    print("Models saved to disk")

def load_model(gen_json_path='modelGenerator.json', gen_weights_path='modelGen.h5'):
    with open(gen_json_path, 'r') as f:
        loaded_model = model_from_json(f.read())
    loaded_model.load_weights(gen_weights_path)
    loaded_model.compile(loss='binary_crossentropy', optimizer='rmsprop', metrics=['accuracy'])
    print("Model loaded from disk")
    return loaded_model

# ==================== INFERENCE ====================
def colorize_image(model, image_path, size=256):
    img = cv2.imread(image_path).astype("float32")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size))
    
    img = img / 255.0
    img = img.reshape(1, size, size, 3)
    
    prediction = model(img, training=True)
    result = tf.keras.preprocessing.image.array_to_img(prediction[0])
    return result

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    # Initialize models
    generator = Generator()
    discriminator = Discriminator()
    
    # Load data
    color_data, gray_data = load_dataset(
        '/content/landscape Images/color',
        '/content/landscape Images/gray',
        limit=2000
    )
    
    # Create datasets
    train_gray, train_color, test_gray, test_color = create_datasets(
        color_data, gray_data, batch_size=BATCH_SIZE
    )
    
    # Visualize sample
    plot_images(tf.data.Dataset.from_tensor_slices(color_data).batch(4),
                tf.data.Dataset.from_tensor_slices(gray_data).batch(4))
    
    # Train
    gen_losses, disc_losses = fit(
        tf.data.Dataset.zip((train_gray, train_color)), 
        epochs=EPOCHS
    )
    
    # Plot losses
    plot_loss_history(gen_losses, disc_losses)
    
    # Generate samples
    for inp, tar in tf.data.Dataset.zip((test_gray, test_color)).take(5):
        generate_images(generator, inp, tar)
    
    # Save models
    save_model(generator, discriminator)
