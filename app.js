document.addEventListener('DOMContentLoaded', async () => {
    try {
        const response = await fetch('data.json');
        if (!response.ok) {
            throw new Error(`HTTP error! Status: ${response.status}`);
        }
        const data = await response.json();
        
        // 1. Render Matrices
        const matricesContainer = document.getElementById('matrices-container');
        const matrices = [
            { id: 'adjacency', name: 'Adjacency Matrix' },
            { id: 'incidence', name: 'Incidence Matrix' },
            { id: 'degree', name: 'Degree Matrix' },
            { id: 'laplacian', name: 'Laplacian Matrix' }
        ];
        
        const formatMatrix = (matrix) => {
            return matrix.map(row => {
                return row.map(val => val.toString().padStart(3, ' ')).join(' ');
            }).join('\n');
        };

        const generateMatrixCard = (id, name, matrixData) => {
            const card = document.createElement('div');
            card.className = 'matrix-card';
            card.innerHTML = `
                <h3>${name}</h3>
                <div class="matrix-display">${formatMatrix(matrixData)}</div>
            `;
            return card;
        };

        matrices.forEach((m, index) => {
            // Add staggered animation delay
            const card = generateMatrixCard(m.id, m.name, data.matrices[m.id]);
            card.style.animationDelay = `${index * 0.15}s`;
            card.style.animation = `fadeInUp 0.8s ease-out forwards`;
            card.style.opacity = '0'; // For animation
            matricesContainer.appendChild(card);
        });

        // 2. Render Embeddings Table
        const tbody = document.querySelector('#embeddings-table tbody');
        data.nodes.forEach((node, index) => {
            const tr = document.createElement('tr');
            
            // Format embedding features to badges
            const embeddingsHTML = data.embeddings[index].map(val => {
                return `<span class="embedding-val">${val.toFixed(4)}</span>`;
            }).join(' ');

            tr.innerHTML = `
                <td>${index}</td>
                <td><strong>${node}</strong></td>
                <td>${data.node_features[index][0].toFixed(2)}</td>
                <td>${embeddingsHTML}</td>
            `;
            tbody.appendChild(tr);
        });

    } catch (error) {
        console.error("Failed to load data.json:", error);
        document.getElementById('matrices-container').innerHTML = 
            `<p style="color: #ef4444;">Error loading data. Make sure you run the frontend through a web server (e.g., using python -m http.server).</p>`;
    }
});
