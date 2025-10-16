#!/usr/bin/env python3
 
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
 
import os
import cv2
import numpy
import string
import random
import argparse
import tensorflow as tf
import tensorflow.keras as keras
 
# 配置 GPU 使用 MPS（Mac M4 GPU）
def setup_gpu():
    # 检查可用的物理设备
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        try:
            # 启用内存增长，避免一次性占用所有 GPU 内存
            for device in physical_devices:
                tf.config.experimental.set_memory_growth(device, True)
            print(f"✅ 使用 GPU 进行训练: {physical_devices}")
            return '/GPU:0'
        except RuntimeError as e:
            print(f"GPU 配置错误: {e}")
    
    # 如果没有 GPU，使用 CPU
    print("❌ 未找到 GPU，使用 CPU 进行训练")
    return '/CPU:0'
 
# Build a Keras model given some parameters
def create_model(captcha_length, captcha_num_symbols, input_shape, model_depth=5, module_size=2):
    input_tensor = keras.Input(input_shape)
    x = input_tensor
    for i, module_length in enumerate([module_size] * model_depth):
        for j in range(module_length):
            x = keras.layers.Conv2D(32*2**min(i, 3), kernel_size=3, padding='same', kernel_initializer='he_uniform')(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Activation('relu')(x)
        x = keras.layers.MaxPooling2D(2)(x)
 
    x = keras.layers.Flatten()(x)
    x = [keras.layers.Dense(captcha_num_symbols, activation='softmax', name='char_%d'%(i+1))(x) for i in range(captcha_length)]
    model = keras.Model(inputs=input_tensor, outputs=x)
 
    return model
 
# A Sequence represents a dataset for training in Keras
# In this case, we have a folder full of images
# Elements of a Sequence are *batches* of images, of some size batch_size
class ImageSequence(keras.utils.Sequence):
    def __init__(self, directory_name, batch_size, captcha_length, captcha_symbols, captcha_width, captcha_height):
        self.directory_name = directory_name
        self.batch_size = batch_size
        self.captcha_length = captcha_length
        self.captcha_symbols = captcha_symbols
        self.captcha_width = captcha_width
        self.captcha_height = captcha_height
 
        file_list = os.listdir(self.directory_name)
        # 只保留 .png 文件
        file_list = [f for f in file_list if f.endswith('.png')]
        self.files = dict(zip(map(lambda x: x.split('.')[0], file_list), file_list))
        self.used_files = []
        self.count = len(file_list)
        self.indexes = numpy.arange(self.count)
        numpy.random.shuffle(self.indexes)
        
        # 重置文件列表用于每个 epoch
        self.all_files = list(self.files.keys())
        print(f"找到 {self.count} 个训练样本在 {directory_name}")
 
    def __len__(self):
        return int(numpy.floor(self.count / self.batch_size))
 
    def on_epoch_end(self):
        # 在每个 epoch 结束时重新洗牌
        numpy.random.shuffle(self.indexes)
        self.used_files = []
        self.all_files = list(self.files.keys())  # 重置文件列表
 
    def __getitem__(self, idx):
        X = numpy.zeros((self.batch_size, self.captcha_height, self.captcha_width, 3), dtype=numpy.float32)
        # 修改：将 y 改为字典格式，每个字符一个输出
        y = {
            f'char_{i+1}': numpy.zeros((self.batch_size, len(self.captcha_symbols)), dtype=numpy.uint8)
            for i in range(self.captcha_length)
        }
 
        for i in range(self.batch_size):
            if len(self.all_files) == 0:
                # 如果所有文件都已使用，重新填充
                self.all_files = list(self.files.keys())
                
            random_image_label = random.choice(self.all_files)
            random_image_file = self.files[random_image_label]
 
            # We've used this image now, so we can't repeat it in this iteration
            self.used_files.append(random_image_label)
            self.all_files.remove(random_image_label)
 
            # We have to scale the input pixel values to the range [0, 1] for
            # Keras so we divide by 255 since the image is 8-bit RGB
            image_path = os.path.join(self.directory_name, random_image_file)
            raw_data = cv2.imread(image_path)
            
            if raw_data is None:
                print(f"警告: 无法读取图像 {image_path}")
                # 如果无法读取图像，跳过这个样本
                i = i - 1  # 回退索引
                continue
                
            # 调整图像尺寸以确保一致性
            if raw_data.shape[0] != self.captcha_height or raw_data.shape[1] != self.captcha_width:
                raw_data = cv2.resize(raw_data, (self.captcha_width, self.captcha_height))
                
            rgb_data = cv2.cvtColor(raw_data, cv2.COLOR_BGR2RGB)
            processed_data = numpy.array(rgb_data) / 255.0
            X[i] = processed_data
 
            # We have a little hack here - we save captchas as TEXT_num.png if there is more than one captcha with the text "TEXT"
            # So the real label should have the "_num" stripped out.
 
            random_image_label = random_image_label.split('_')[0]
 
            # 修改：使用字典键名而不是列表索引
            for j, ch in enumerate(random_image_label):
                if j < self.captcha_length:  # 确保不超出范围
                    y[f'char_{j+1}'][i, :] = 0
                    y[f'char_{j+1}'][i, self.captcha_symbols.find(ch)] = 1
 
        return X, y
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--width', help='Width of captcha image', type=int)
    parser.add_argument('--height', help='Height of captcha image', type=int)
    parser.add_argument('--length', help='Length of captchas in characters', type=int)
    parser.add_argument('--batch-size', help='How many images in training captcha batches', type=int)
    parser.add_argument('--train-dataset', help='Where to look for the training image dataset', type=str)
    parser.add_argument('--validate-dataset', help='Where to look for the validation image dataset', type=str)
    parser.add_argument('--output-model', help='Where to save the trained model', type=str)
    parser.add_argument('--input-model', help='Where to look for the input model to continue training', type=str)
    parser.add_argument('--epochs', help='How many training epochs to run', type=int)
    parser.add_argument('--symbols', help='File with the symbols to use in captchas', type=str)
    args = parser.parse_args()
 
    if args.width is None:
        print("Please specify the captcha image width")
        exit(1)
 
    if args.height is None:
        print("Please specify the captcha image height")
        exit(1)
 
    if args.length is None:
        print("Please specify the captcha length")
        exit(1)
 
    if args.batch_size is None:
        print("Please specify the training batch size")
        exit(1)
 
    if args.epochs is None:
        print("Please specify the number of training epochs to run")
        exit(1)
 
    if args.train_dataset is None:
        print("Please specify the path to the training data set")
        exit(1)
 
    if args.validate_dataset is None:
        print("Please specify the path to the validation data set")
        exit(1)
 
    if args.output_model is None:
        print("Please specify a name for the trained model")
        exit(1)
 
    if args.symbols is None:
        print("Please specify the captcha symbols file")
        exit(1)
 
    captcha_symbols = None
    with open(args.symbols) as symbols_file:
        captcha_symbols = symbols_file.readline().strip()
 
    print(f"使用符号集: {captcha_symbols}")
    print(f"符号数量: {len(captcha_symbols)}")
 
    # 设置 GPU 设备
    device = setup_gpu()
    
    with tf.device(device):
        print("正在创建模型...")
        model = create_model(args.length, len(captcha_symbols), (args.height, args.width, 3))
 
        if args.input_model is not None:
            print(f"从 {args.input_model} 加载权重...")
            model.load_weights(args.input_model)
 
 
#####make some changes on accuracy for _ in range(args.length)
            
        model.compile(
        optimizer=keras.optimizers.Adam(1e-3, amsgrad=True),
        loss='categorical_crossentropy',
        metrics=['accuracy'for _ in range(args.length)]
        )
 
        model.summary()
 
        print("正在加载训练数据...")
        training_data = ImageSequence(args.train_dataset, args.batch_size, args.length, captcha_symbols, args.width, args.height)
        validation_data = ImageSequence(args.validate_dataset, args.batch_size, args.length, captcha_symbols, args.width, args.height)
 
        print(f"训练样本数: {training_data.count}")
        print(f"验证样本数: {validation_data.count}")
        print(f"每个 epoch 的批次数: {len(training_data)}")
 
        callbacks = [
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(args.output_model + '.h5', save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=1)
        ]
 
        # Save the model architecture to JSON
        with open(args.output_model + ".json", "w") as json_file:
            json_file.write(model.to_json())
 
        try:
            print("开始训练...")
            # 使用最基本的参数
            history = model.fit(
                training_data,
                validation_data=validation_data,
                epochs=args.epochs,
                callbacks=callbacks
                # 移除所有可选参数以避免兼容性问题
            )
            
            print("训练完成！")
            
            # 保存最终模型
            model.save_weights(args.output_model + '_final.h5')
            print(f"模型已保存为 {args.output_model}_final.h5")
            
        except KeyboardInterrupt:
            print('KeyboardInterrupt caught, saving current weights as ' + args.output_model + '_resume.h5')
            model.save_weights(args.output_model + '_resume.h5')
        except Exception as e:
            print(f"训练过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
 
if __name__ == '__main__':
    main()
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
    ####GPU 配置：添加了 setup_gpu() 函数自动检测和配置 M4 GPU
###参数名修复：--output-model-name → --output-model 保持一致
###数据序列修复：修复了 ImageSequence 中的数据重复使用问题
###错误处理：添加了图像读取错误处理和更详细的日志
###Keras 更新：将 fit_generator 改为 fit（新版本推荐）
###回调函数：添加了学习率调度和更好的早停策略
###strip() 修复：读取符号文件时去除换行符
 
 
 
 
    #######
