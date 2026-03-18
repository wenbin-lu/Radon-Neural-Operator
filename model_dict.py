from model.RNO_2D import Model as RNO_2D


def get_model(args):
    model_dict = {
        'RNO_2D': RNO_2D,
    }
    return model_dict[args.model]
