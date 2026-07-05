from tools.models import smallcnn, largecnn, smalllstm, lstmwithattention, RNN, ResNet, ResidualBlock


def load_model(args):
    if args.n_fft == 2048 and args.hop_length == 512:
        if args.model == 'smallcnn':
            model = smallcnn(args.num_classes, 224)
        elif args.model == 'largecnn':
            model = largecnn(args.num_classes, 768)
        elif args.model == 'smalllstm':  # TODO
            model = smalllstm(args.num_classes, 128)
        elif args.model == 'lstmwithattention':  # TODO
            model = lstmwithattention(args.num_classes, args.n_mfcc, 32)
        elif args.model == 'RNN':
            model = RNN(args.num_classes, args.n_mfcc)
        elif args.model == 'ResNet':
            model = ResNet(ResidualBlock, [2, 2, 2], args.num_classes, 64)
    elif args.n_fft == 400 and args.hop_length == 160:
        if args.model == 'smallcnn':
            model = smallcnn(args.num_classes, 3072)
        elif args.model == 'largecnn':
            model = largecnn(args.num_classes, 12288)
        elif args.model == 'smalllstm':
            model = smalllstm(args.num_classes, 128)
        elif args.model == 'lstmwithattention':
            model = lstmwithattention(args.num_classes, args.n_mfcc, 101)
        elif args.model == 'RNN':
            model = RNN(args.num_classes, args.n_mfcc)
        elif args.model == 'ResNet':
            model = ResNet(ResidualBlock, [2, 2, 2], args.num_classes, 384)
    else:
        raise "Unsupported n_fft and hop_length combination. Please check your parameters."
    return model
