"""Save and load trained models."""
import numpy as np
import torch


def save_model(net, test_rows, path):
    trained_weights = {}
    for weight_name, weight in net.named_parameters():
        if weight.requires_grad:
            trained_weights[weight_name] = weight.detach().cpu()

    torch.save({"weights": trained_weights, "test_rows": torch.as_tensor(test_rows)}, path)


def load_model(net, test_rows, path):
    """Put saved weights into a freshly built model."""
    saved = torch.load(path, map_location="cpu", weights_only=True)

    # make sure this model was never trained on the cats we test it on
    assert np.array_equal(saved["test_rows"].numpy(), test_rows), "saved with different folds"

    net.load_state_dict(saved["weights"], strict=False)      # frozen PANN weights are not in the file
    return net
