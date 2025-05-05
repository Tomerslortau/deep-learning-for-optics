import torch
import numpy as np
import argparse
from models import ModelWithResiduals, ModelWithFullyConnected
from utils.dataloader import OpticsDataset, unnormalize
def load_model(model_path, input_dim, output_dim):
    """Load a model from checkpoint"""
    checkpoint = torch.load(model_path)
    model_type = checkpoint.get('model_type', 'residuals')
    
    model = ModelWithResiduals(
            input_dim,
            2048,
            output_dim,
            5
        )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model 

def evaluate_single_input(model, input_data, dataset):
    """Evaluate a single input using the same normalization as training"""
    # Load the dataset to get normalization parameters
    input_mean = dataset.input_mean
    input_std = dataset.input_std
    output_mean = dataset.output_mean
    output_std = dataset.output_std
    NaN_rays_id = dataset.NaN_rays_id
    
    input_data = input_data[:, NaN_rays_id]
    print("after removing NaN rays",input_data.shape)
    # Normalize input
    normalized_input = (input_data - input_mean) / input_std
    
    
    # Convert input to tensor
    input_tensor = torch.FloatTensor(normalized_input)
    
    # Add batch dimension if needed
    if len(input_tensor.shape) == 1:
        input_tensor = input_tensor.unsqueeze(0)
    
    # Get prediction
    with torch.no_grad():
        prediction = model(input_tensor)
    
    # Convert to numpy and denormalize
    prediction = prediction.numpy()
    prediction = unnormalize(prediction, output_mean, output_std)
    
    return prediction, input_mean, input_std, output_mean, output_std

def main():
    parser = argparse.ArgumentParser(description='Evaluate a single input on a trained model')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Path to input data file')
    args = parser.parse_args()
    #load the dataset
    data_path = "./stacked_patent"
    dataset = OpticsDataset(data_path=data_path)
    input_size = dataset.inputs.shape[1]
    output_size = dataset.outputs.shape[1]

    # Load model and get dataset path
    print(f"Loading model from {args.model}")
    model = load_model(args.model, input_size, output_size)
    
    
    # Load input data
    print(f"\nLoading input data from {args.input}")

    data = np.load(args.input)
    print(data)
    input_data = data['output'] #output is the input for the model
    #reshape input to 1D
    input_data = input_data.reshape(1, -1)
    print(input_data.shape)
    real_output = data['input']
    
    # Get prediction with proper normalization
    prediction, input_mean, input_std, output_mean, output_std = evaluate_single_input(model, input_data, dataset)
    
    # Print normalization info
    # Print comparison
    print("\nComparison of predicted vs real output:")
    print("Index\tPredicted\tReal\t\tDifference")
    print("-" * 50)
    print("Real output: ", real_output)
    print("Prediction: ", prediction)
    
    
    # Print statistics
    print("\nStatistics:")
    print(f"Mean absolute error: {np.mean(np.abs(prediction - real_output)):.6f}")
    print(f"Max absolute error: {np.max(np.abs(prediction - real_output)):.6f}")
    print(f"Standard deviation of errors: {np.std(np.abs(prediction - real_output)):.6f}")

if __name__ == "__main__":
    main() 