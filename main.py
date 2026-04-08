import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import json
import torch
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
import os

def main():
    # Ensure public dir exists
    os.makedirs('public', exist_ok=True)
    
    # 1. Identity Nodes and Edges
    # We represent a social network where nodes are users and edges are friendships.
    users = ["Alice", "Bob", "Charlie", "David", "Eve"]
    edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (0, 4)]
    
    G = nx.Graph()
    G.add_nodes_from(range(len(users)))
    G.add_edges_from(edges)
    
    # Optional: node names as labels
    mapping = {i: users[i] for i in range(len(users))}
    
    # Draw and save the graph
    plt.figure(figsize=(8, 6))
    pos = nx.spring_layout(G, seed=42)
    nx.draw(G, pos, labels=mapping, with_labels=True, node_color='lightblue', 
            node_size=2000, font_size=12, font_weight='bold', edge_color='gray')
    plt.title("Social Network Graph representation", fontsize=16)
    plt.savefig('public/graph.png')
    plt.close()
    
    # 2. Node features and Edge features
    # Let node feature be age (normalized roughly)
    node_features = [
        [0.25], # Alice (25)
        [0.30], # Bob (30)
        [0.22], # Charlie (22)
        [0.35], # David (35)
        [0.28], # Eve (28)
    ]
    # Let edge feature be friendship strength (1.0 for all for simplicity)
    edge_features = [[1.0] for _ in edges]
    
    # 3. Compute Incidence, Adjacency, Degree, and Laplacian matrices
    adjacency_matrix = nx.adjacency_matrix(G).todense().tolist()
    incidence_matrix = nx.incidence_matrix(G).todense().tolist()
    
    degree_matrix = np.diag([d for n, d in G.degree()]).tolist()
    laplacian_matrix = nx.laplacian_matrix(G).todense().tolist()
    
    # 4. Construct computational graph and obtain embeddings
    # We use PyTorch Geometric for this.
    x = torch.tensor(node_features, dtype=torch.float)
    # Edge indices need to be in format [2, num_edges], undirected means both directions
    edge_index_list = edges + [(j, i) for i, j in edges]
    edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
    
    data = Data(x=x, edge_index=edge_index)
    
    # Simple GCN model
    class SimpleGCN(torch.nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv1 = GCNConv(in_channels, out_channels)
            
        def forward(self, data):
            x, edge_index = data.x, data.edge_index
            x = self.conv1(x, edge_index)
            # Apply ReLU
            x = torch.relu(x)
            return x
            
    # Initialize model (1 input feature, 4 output embedding features)
    # Using fixed seed for reproducible results
    torch.manual_seed(42)
    model = SimpleGCN(1, 4)
    model.eval()
    
    with torch.no_grad():
        out_embeddings = model(data).tolist()
        
    # Prepare JSON data
    output_data = {
        "nodes": users,
        "edges": edges,
        "node_features": node_features,
        "edge_features": edge_features,
        "matrices": {
            "adjacency": adjacency_matrix,
            "incidence": incidence_matrix,
            "degree": degree_matrix,
            "laplacian": laplacian_matrix
        },
        "embeddings": out_embeddings
    }
    
    with open('public/data.json', 'w') as f:
        json.dump(output_data, f, indent=4)
        
    print("Graph, matrices, and embeddings generated successfully.")

if __name__ == '__main__':
    main()
