from pmlb import fetch_data
from torchvision import transforms, datasets
import numpy


def get_dataset(dataset_name, seed):
    train_data, train_target = fetch_data(dataset_name, return_X_y=True, local_cache_dir='./datasets')
    train_target = train_target.copy()
    train_data = train_data.copy()
    train_data = z_score_norm(train_data)
    numpy.random.seed(seed)
    state = numpy.random.get_state()
    numpy.random.shuffle(train_data)
    numpy.random.set_state(state)
    numpy.random.shuffle(train_target)
    num_points = train_data.shape[0]
    num_fea = train_data.shape[1]
    return train_data, train_target, num_points, num_fea


def z_score_norm(data):
    mu = numpy.mean(data, axis=0)
    sigma = numpy.std(data, axis=0)

    z = (data - mu) / sigma
    return z


def getDLBCL():
    X_y = numpy.loadtxt(open('./datasets/dlbcl_7400.csv', 'rb'), delimiter=',')
    X = X_y[:, :7399]
    X = z_score_norm(X)
    y = X_y[:, 7399:]
    num_points = X.shape[0]
    num_fea = X.shape[1]
    return X, y, num_points, num_fea


def get_image_dataset():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    train_data = datasets.MNIST(root='./datasets/mnist/',
                                transform=transform,
                                train=True, download=True)

    test_data = datasets.MNIST(root='./datasets/mnist/',
                               transform=transform,
                               train=False, download=True)
    x_train = numpy.asarray(train_data.train_data.reshape(60000, 784))
    y_train = train_data.train_labels
    y_train = numpy.asarray(y_train)
    x_test = numpy.asarray(test_data.test_data)
    y_test = numpy.asarray(test_data.test_labels)
    num_points = x_train.shape[0]
    num_fea = x_train.shape[1]
    return x_train, y_train, num_points, num_fea
