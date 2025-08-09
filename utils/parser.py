import argparse


def get_parameter():
    parser = argparse.ArgumentParser(description='')

    # general
    parser.add_argument('-device', default='cuda', type=str, help='cuda/cpu')
    parser.add_argument('-datadir', type=str, default="./data", help="data directory")
    parser.add_argument('-moddir', type=str, default="./checkpoints", help="model directory")
    parser.add_argument('-logdir', default='./logs', type=str, help='log director')
    parser.add_argument('-resdir', default='./results', type=str, help='results directory')
    parser.add_argument('-craftproj', default='craft', type=str, help='craft project')
    parser.add_argument('-modname', type=str, default="0", help="model name")
    parser.add_argument('-ann', default='', type=str, help='annotation')

    # training
    parser.add_argument('-num_classes', default=10, type=int, help='number of class')
    parser.add_argument('-net', default='ResNet18', type=str, help='model architecture')
    parser.add_argument('-lr', default=0.01, type=float, help='initial learning rate')
    parser.add_argument('-opt', default='SGD', type=str, help='initial optimizer')
    parser.add_argument('-dataset', default='CIFAR10', type=str, help='craft dataset')
    parser.add_argument('-batch_size', default=128, type=int, help='batch size')
    parser.add_argument('-epoch', default=40, type=int, help='number of pre-training epochs')
    parser.add_argument('-cali_size', default=0.5, type=float, help='calibration set size')
    parser.add_argument('-num_workers', default=0, type=int, help='number of workers')
    parser.add_argument('-num_ensemble', default=5, type=int, help='number of ensemble models')

    # unlearning attack
    parser.add_argument('-target_ids', default=[], type=int, nargs='+', help='target image IDs')
    parser.add_argument('-ntargets', default=10, type=int, help='number of targets')
    parser.add_argument('-threshold', default=1.0, type=float, help='probability threshold')
    parser.add_argument('-K', default=250, type=int, help='k nearest neighbors')
    parser.add_argument("-lamb", default=0.5, type=float, help="tradeoff parameter")
    parser.add_argument('-tau', default=0.00002, type=float, help='initial unlearning rate')
    parser.add_argument("-alpha", default=0.00000005, type=float, help="initial unlearning noise")
    parser.add_argument('-restarts', default=3, type=int, help='number of restarts')
    parser.add_argument('-craftrate', default=0.01, type=float, help='initial crafting rate')
    parser.add_argument('-ncraftstep', default=60, type=int, help='number of craft steps')
    parser.add_argument('-theta', default=100, type=float, help='theta function')
    parser.add_argument('-attack', type=str, default='all', help='attack confidence type')
    parser.add_argument('-groups', default=5, type=int, help='number of group')
    parser.add_argument('-loss', default='cosine1', type=str)
    parser.add_argument('-paugment', action='store_false', help='do not augment batch during optimization')

    return parser.parse_args()