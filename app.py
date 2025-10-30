"""
ML Flask Application
Supervised and Unsupervised Learning Models with File Upload
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pandas as pd
import numpy as np
import matplotlib
# Set the backend to Agg before importing pyplot
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import time
import io
import base64
import os
from werkzeug.utils import secure_filename

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, silhouette_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans, DBSCAN

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Allowed file extensions
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def create_plot():
    """Helper function to create matplotlib plot and convert to base64"""
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight', dpi=100)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close('all')  # Close all figures to free memory
    return plot_url

def convert_dtypes_to_string(dtypes_dict):
    """Convert pandas dtypes to strings for JSON serialization"""
    return {col: str(dtype) for col, dtype in dtypes_dict.items()}

def analyze_dataset(df):
    """Analyze dataset and return information about features"""
    analysis = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': convert_dtypes_to_string(df.dtypes.to_dict()),
        'missing_values': df.isnull().sum().to_dict(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
        'head': df.head().to_dict('records'),
        'description': df.describe().to_dict()
    }
    return analysis

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        # Check if file was uploaded
        if 'file' not in request.files:
            return render_template('upload.html', error='No file selected')
        
        file = request.files['file']
        
        if file.filename == '':
            return render_template('upload.html', error='No file selected')
        
        if file and allowed_file(filename=file.filename):
            try:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Read the file
                if filename.endswith('.csv'):
                    df = pd.read_csv(filepath)
                else:
                    df = pd.read_excel(filepath)
                
                # Analyze dataset
                analysis = analyze_dataset(df)
                
                # Store in session - convert all to JSON serializable types
                session['dataset_info'] = {
                    'filename': filename,
                    'filepath': filepath,
                    'analysis': analysis,
                    'df_columns': list(df.columns)
                }
                
                return render_template('upload.html', 
                                     analysis=analysis, 
                                     filename=filename,
                                     success='File uploaded successfully')
                
            except Exception as e:
                return render_template('upload.html', error=f'Error processing file: {str(e)}')
        else:
            return render_template('upload.html', error='Invalid file type. Please upload CSV or Excel files.')
    
    return render_template('upload.html')

@app.route('/supervised', methods=['GET', 'POST'])
def supervised():
    if 'dataset_info' not in session:
        return redirect(url_for('upload'))
    
    dataset_info = session['dataset_info']
    analysis = dataset_info['analysis']
    
    if request.method == 'POST':
        # Get selected features and target
        selected_features = request.form.getlist('features')
        target_feature = request.form.get('target')
        model_type = request.form.get('model')
        
        if not selected_features or not target_feature:
            return render_template('supervised.html', 
                                 analysis=analysis,
                                 error='Please select features and target variable')
        
        # Store selections in session - ensure JSON serializable
        session['supervised_selections'] = {
            'features': selected_features,
            'target': target_feature,
            'model_type': model_type,
            'parameters': request.form.to_dict()
        }
        
        # Run analysis immediately after form submission
        return run_supervised_analysis()
    
    return render_template('supervised.html', analysis=analysis)

@app.route('/unsupervised', methods=['GET', 'POST'])
def unsupervised():
    if 'dataset_info' not in session:
        return redirect(url_for('upload'))
    
    dataset_info = session['dataset_info']
    analysis = dataset_info['analysis']
    
    if request.method == 'POST':
        # Get selected features
        selected_features = request.form.getlist('features')
        model_type = request.form.get('model')
        
        if not selected_features:
            return render_template('unsupervised.html', 
                                 analysis=analysis,
                                 error='Please select at least one feature')
        
        # Store selections in session - ensure JSON serializable
        session['unsupervised_selections'] = {
            'features': selected_features,
            'model_type': model_type,
            'parameters': request.form.to_dict()
        }
        
        # Run analysis immediately after form submission
        return run_unsupervised_analysis()
    
    return render_template('unsupervised.html', analysis=analysis)

def run_supervised_analysis():
    """Run supervised learning analysis - separated from route to avoid session issues"""
    try:
        if 'dataset_info' not in session or 'supervised_selections' not in session:
            return redirect(url_for('upload'))
        
        dataset_info = session['dataset_info']
        selections = session['supervised_selections']
        
        # Load dataset
        filepath = dataset_info['filepath']
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath)
        
        # Prepare data
        X = df[selections['features']]
        y = df[selections['target']]
        
        # Handle categorical variables
        categorical_columns = X.select_dtypes(include=['object']).columns
        if not categorical_columns.empty:
            X = pd.get_dummies(X, columns=categorical_columns, drop_first=True)
        
        # Encode target if categorical
        if y.dtype == 'object':
            le = LabelEncoder()
            y_encoded = le.fit_transform(y)
            class_names = le.classes_.tolist()  # Convert to list for JSON serialization
        else:
            y_encoded = y
            class_names = None
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        results = {}
        plots = []
        
        if selections['model_type'] == 'decision_tree':
            # Decision Tree parameters
            max_depth = int(selections['parameters'].get('max_depth', 10))
            min_samples_split = int(selections['parameters'].get('min_samples_split', 2))
            min_samples_leaf = int(selections['parameters'].get('min_samples_leaf', 1))
            
            # Train model
            dt_start = time.time()
            dt = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=42
            )
            dt.fit(X_train_scaled, y_train)
            dt_end = time.time()
            
            y_pred = dt.predict(X_test_scaled)
            
            # Calculate metrics
            results = {
                'model': 'Decision Tree',
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'precision': float(precision_score(y_test, y_pred, average='weighted')),
                'recall': float(recall_score(y_test, y_pred, average='weighted')),
                'f1_score': float(f1_score(y_test, y_pred, average='weighted')),
                'training_time': float(dt_end - dt_start),
                'parameters': {
                    'max_depth': max_depth,
                    'min_samples_split': min_samples_split,
                    'min_samples_leaf': min_samples_leaf
                }
            }
            
            # Create confusion matrix
            fig, ax = plt.subplots(figsize=(8, 6))
            cm = confusion_matrix(y_test, y_pred)
            if class_names:
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           xticklabels=class_names,
                           yticklabels=class_names, ax=ax)
            else:
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_title('Confusion Matrix - Decision Tree')
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')
            cm_plot = create_plot()
            plots.append({'title': 'Confusion Matrix', 'image': cm_plot})
            
            # Feature importance
            if hasattr(dt, 'feature_importances_'):
                fig, ax = plt.subplots(figsize=(10, 6))
                feature_importance = dt.feature_importances_
                indices = np.argsort(feature_importance)[::-1]
                features_sorted = [X.columns[i] for i in indices]
                
                ax.barh(range(len(feature_importance)), feature_importance[indices])
                ax.set_yticks(range(len(feature_importance)))
                ax.set_yticklabels(features_sorted)
                ax.set_title('Feature Importance - Decision Tree')
                ax.set_xlabel('Importance Score')
                ax.invert_yaxis()
                feature_plot = create_plot()
                plots.append({'title': 'Feature Importance', 'image': feature_plot})
            
        elif selections['model_type'] == 'knn':
            # KNN parameters
            k_value = int(selections['parameters'].get('k_value', 5))
            weights = selections['parameters'].get('weights', 'uniform')
            algorithm = selections['parameters'].get('algorithm', 'auto')
            metric = selections['parameters'].get('metric', 'minkowski')
            p_value = int(selections['parameters'].get('p', 2))
            
            # Train model
            knn_start = time.time()
            knn = KNeighborsClassifier(
                n_neighbors=k_value,
                weights=weights,
                algorithm=algorithm,
                metric=metric,
                p=p_value
            )
            knn.fit(X_train_scaled, y_train)
            knn_end = time.time()
            
            y_pred = knn.predict(X_test_scaled)
            
            # Calculate metrics
            results = {
                'model': 'K-Nearest Neighbors',
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'precision': float(precision_score(y_test, y_pred, average='weighted')),
                'recall': float(recall_score(y_test, y_pred, average='weighted')),
                'f1_score': float(f1_score(y_test, y_pred, average='weighted')),
                'training_time': float(knn_end - knn_start),
                'parameters': {
                    'k_value': k_value,
                    'weights': weights,
                    'algorithm': algorithm,
                    'metric': metric,
                    'p': p_value
                }
            }
            
            # Create confusion matrix
            fig, ax = plt.subplots(figsize=(8, 6))
            cm = confusion_matrix(y_test, y_pred)
            if class_names:
                sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                           xticklabels=class_names,
                           yticklabels=class_names, ax=ax)
            else:
                sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax)
            ax.set_title('Confusion Matrix - KNN')
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')
            cm_plot = create_plot()
            plots.append({'title': 'Confusion Matrix', 'image': cm_plot})
            
            # K vs Accuracy plot
            fig, ax = plt.subplots(figsize=(8, 5))
            k_values = list(range(1, 16))
            accuracies = []
            for k in k_values:
                knn_temp = KNeighborsClassifier(n_neighbors=k)
                knn_temp.fit(X_train_scaled, y_train)
                y_pred_temp = knn_temp.predict(X_test_scaled)
                accuracies.append(float(accuracy_score(y_test, y_pred_temp)))
            
            ax.plot(k_values, accuracies, marker='o', linewidth=2, markersize=6)
            ax.axvline(x=k_value, color='red', linestyle='--', alpha=0.7, label=f'Selected k={k_value}')
            ax.set_title('K Value vs Accuracy')
            ax.set_xlabel('K Value')
            ax.set_ylabel('Accuracy')
            ax.grid(True, alpha=0.3)
            ax.legend()
            k_plot = create_plot()
            plots.append({'title': 'K vs Accuracy', 'image': k_plot})
        
        # Metrics comparison bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        values = [results['accuracy'], results['precision'], results['recall'], results['f1_score']]
        
        bars = ax.bar(metrics, values, color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
        ax.set_ylim(0, 1)
        ax.set_title('Model Performance Metrics')
        ax.set_ylabel('Score')
        for i, v in enumerate(values):
            ax.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
        
        metrics_plot = create_plot()
        plots.append({'title': 'Performance Metrics', 'image': metrics_plot})
        
        # Classification report
        classification_rep = classification_report(y_test, y_pred, output_dict=True)
        # Convert numpy types to native Python types for JSON serialization
        serializable_report = {}
        for key, value in classification_rep.items():
            if isinstance(value, dict):
                serializable_report[key] = {k: float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v 
                                          for k, v in value.items()}
            else:
                serializable_report[key] = float(value) if isinstance(value, (np.floating, float)) else int(value) if isinstance(value, (np.integer, int)) else value
        
        results['classification_report'] = serializable_report
        
        return render_template('results.html', 
                             results=results, 
                             plots=plots, 
                             learning_type='supervised',
                             model_type=selections['model_type'],
                             features_used=selections['features'],
                             target_used=selections['target'])
    
    except Exception as e:
        return render_template('error.html', error=str(e))

def run_unsupervised_analysis():
    """Run unsupervised learning analysis - separated from route to avoid session issues"""
    try:
        if 'dataset_info' not in session or 'unsupervised_selections' not in session:
            return redirect(url_for('upload'))
        
        dataset_info = session['dataset_info']
        selections = session['unsupervised_selections']
        
        # Load dataset
        filepath = dataset_info['filepath']
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath)
        
        # Prepare data
        X = df[selections['features']]
        
        # Handle categorical variables
        categorical_columns = X.select_dtypes(include=['object']).columns
        if not categorical_columns.empty:
            X = pd.get_dummies(X, columns=categorical_columns, drop_first=True)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        results = {}
        plots = []
        
        if selections['model_type'] == 'kmeans':
            # KMeans parameters
            n_clusters = int(selections['parameters'].get('n_clusters', 5))
            max_iter = int(selections['parameters'].get('max_iter', 300))
            
            # Train model
            start_time = time.time()
            kmeans = KMeans(
                n_clusters=n_clusters,
                max_iter=max_iter,
                random_state=42
            )
            kmeans_labels = kmeans.fit_predict(X_scaled)
            end_time = time.time()
            
            # Calculate metrics
            silhouette_avg = float(silhouette_score(X_scaled, kmeans_labels))
            
            results = {
                'model': 'K-Means Clustering',
                'silhouette_score': silhouette_avg,
                'training_time': float(end_time - start_time),
                'n_clusters': n_clusters,
                'parameters': {
                    'n_clusters': n_clusters,
                    'max_iter': max_iter
                }
            }
            
            # Elbow method plot
            fig, ax = plt.subplots(figsize=(8, 5))
            wcss = []
            K_range = list(range(1, 11))
            for k in K_range:
                kmeans_temp = KMeans(n_clusters=k, random_state=42)
                kmeans_temp.fit(X_scaled)
                wcss.append(float(kmeans_temp.inertia_))
            
            ax.plot(K_range, wcss, marker='o', linewidth=2, markersize=6)
            ax.axvline(x=n_clusters, color='red', linestyle='--', alpha=0.7, label=f'Selected k={n_clusters}')
            ax.set_title('Elbow Method for Optimal K')
            ax.set_xlabel('Number of Clusters')
            ax.set_ylabel('WCSS (Within-Cluster Sum of Squares)')
            ax.grid(True, alpha=0.3)
            ax.legend()
            elbow_plot = create_plot()
            plots.append({'title': 'Elbow Method', 'image': elbow_plot})
            
            # Cluster visualization (first two features)
            fig, ax = plt.subplots(figsize=(10, 6))
            scatter = ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels, cmap='viridis', s=50, alpha=0.7)
            plt.colorbar(scatter, ax=ax)
            ax.set_title(f'K-Means Clustering (k={n_clusters})')
            ax.set_xlabel(f'{selections["features"][0]} (Standardized)')
            ax.set_ylabel(f'{selections["features"][1]} (Standardized)' if len(selections["features"]) > 1 else 'Feature 2 (Standardized)')
            cluster_plot = create_plot()
            plots.append({'title': 'Cluster Visualization', 'image': cluster_plot})
            
            # Cluster distribution
            fig, ax = plt.subplots(figsize=(8, 5))
            cluster_counts = pd.Series(kmeans_labels).value_counts().sort_index()
            bars = ax.bar(cluster_counts.index, cluster_counts.values, color='skyblue')
            ax.set_title('Cluster Distribution')
            ax.set_xlabel('Cluster')
            ax.set_ylabel('Number of Points')
            for i, count in enumerate(cluster_counts.values):
                ax.text(i, count + 0.1, str(count), ha='center', va='bottom')
            distribution_plot = create_plot()
            plots.append({'title': 'Cluster Distribution', 'image': distribution_plot})
            
        elif selections['model_type'] == 'dbscan':
            # DBSCAN parameters
            eps = float(selections['parameters'].get('eps', 0.5))
            min_samples = int(selections['parameters'].get('min_samples', 5))
            
            # Train model
            start_time = time.time()
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            dbscan_labels = dbscan.fit_predict(X_scaled)
            end_time = time.time()
            
            # Calculate metrics
            unique_labels = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
            if unique_labels > 1:
                silhouette_avg = float(silhouette_score(X_scaled, dbscan_labels))
            else:
                silhouette_avg = float('nan')
            
            n_noise = list(dbscan_labels).count(-1)
            
            results = {
                'model': 'DBSCAN Clustering',
                'silhouette_score': silhouette_avg,
                'training_time': float(end_time - start_time),
                'n_clusters': unique_labels,
                'n_noise': n_noise,
                'parameters': {
                    'eps': eps,
                    'min_samples': min_samples
                }
            }
            
            # Cluster visualization (first two features)
            fig, ax = plt.subplots(figsize=(10, 6))
            scatter = ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=dbscan_labels, cmap='viridis', s=50, alpha=0.7)
            plt.colorbar(scatter, ax=ax)
            ax.set_title(f'DBSCAN Clustering\n(eps={eps}, min_samples={min_samples})')
            ax.set_xlabel(f'{selections["features"][0]} (Standardized)')
            ax.set_ylabel(f'{selections["features"][1]} (Standardized)' if len(selections["features"]) > 1 else 'Feature 2 (Standardized)')
            cluster_plot = create_plot()
            plots.append({'title': 'Cluster Visualization', 'image': cluster_plot})
            
            # Noise points visualization
            fig, ax = plt.subplots(figsize=(8, 5))
            is_noise = (dbscan_labels == -1)
            noise_count = np.sum(is_noise)
            non_noise_count = len(dbscan_labels) - noise_count
            bars = ax.bar(['Noise Points', 'Clustered Points'], [noise_count, non_noise_count], color=['red', 'green'])
            ax.set_title('DBSCAN: Noise vs Clustered Points')
            ax.set_ylabel('Number of Points')
            for i, count in enumerate([noise_count, non_noise_count]):
                ax.text(i, count + 0.1, str(count), ha='center', va='bottom')
            noise_plot = create_plot()
            plots.append({'title': 'Noise Analysis', 'image': noise_plot})
        
        return render_template('results.html', 
                             results=results, 
                             plots=plots, 
                             learning_type='unsupervised',
                             model_type=selections['model_type'],
                             features_used=selections['features'])
    
    except Exception as e:
        return render_template('error.html', error=str(e))

# Remove the old route-based analysis functions and use the new ones directly
@app.route('/run_supervised')
def run_supervised():
    return run_supervised_analysis()

@app.route('/run_unsupervised')
def run_unsupervised():
    return run_unsupervised_analysis()

@app.route('/clear_session')
def clear_session():
    session.clear()
    return redirect(url_for('index'))

if __name__ == '__main__':
    # Create upload directory if it doesn't exist
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    
    app.run(debug=True, host='0.0.0.0', port=5000)