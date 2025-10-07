import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional
import logging
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
import plotly.graph_objects as go
import plotly.express as px

def plot_feature_importance(feature_importance: pd.DataFrame, top_n: int = 15, save_path: Optional[str] = None):
    """Plot feature importance with a clean visualization"""
    plt.figure(figsize=(12, 8))
    
    # Get top N features
    top_features = feature_importance.head(top_n)
    
    # Create horizontal bar plot
    colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
    bars = plt.barh(range(len(top_features)), top_features['importance'], color=colors)
    
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.title(f'Top {top_n} Feature Importances', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    
    # Add value labels on bars
    for i, (bar, importance) in enumerate(zip(bars, top_features['importance'])):
        plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{importance:.3f}', ha='left', va='center', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logging.info(f"Feature importance plot saved to {save_path}")
    
    plt.show()

def plot_churn_distribution(df: pd.DataFrame, save_path: Optional[str] = None):
    """Plot churn distribution with multiple visualizations"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Churn distribution pie chart
    churn_counts = df['churn'].value_counts()
    colors = ['#2E8B57', '#DC143C']
    axes[0, 0].pie(churn_counts.values, labels=['Retained', 'Churned'], 
                   autopct='%1.1f%%', colors=colors, startangle=90)
    axes[0, 0].set_title('Churn Distribution', fontsize=14, fontweight='bold')
    
    # Churn by tenure
    sns.boxplot(data=df, x='churn', y='tenure', ax=axes[0, 1])
    axes[0, 1].set_title('Churn Distribution by Tenure', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Churn (0: Retained, 1: Churned)')
    
    # Churn by monthly charges
    sns.boxplot(data=df, x='churn', y='monthly_charges', ax=axes[1, 0])
    axes[1, 0].set_title('Churn Distribution by Monthly Charges', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Churn (0: Retained, 1: Churned)')
    
    # Churn rate by contract type
    if 'contract' in df.columns:
        churn_by_contract = df.groupby('contract')['churn'].mean().sort_values(ascending=False)
        axes[1, 1].bar(range(len(churn_by_contract)), churn_by_contract.values, 
                      color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[1, 1].set_xticks(range(len(churn_by_contract)))
        axes[1, 1].set_xticklabels(churn_by_contract.index, rotation=45)
        axes[1, 1].set_title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
        axes[1, 1].set_ylabel('Churn Rate')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logging.info(f"Churn distribution plot saved to {save_path}")
    
    plt.show()

def plot_model_performance(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, 
                          model_name: str = "Model", save_path: Optional[str] = None):
    """Plot comprehensive model performance metrics"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['Retained', 'Churned'],
                yticklabels=['Retained', 'Churned'])
    axes[0, 0].set_title(f'{model_name} - Confusion Matrix', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('True Label')
    axes[0, 0].set_xlabel('Predicted Label')
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = np.trapz(tpr, fpr)
    axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title(f'{model_name} - ROC Curve')
    axes[0, 1].legend(loc="lower right")
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    axes[1, 0].plot(recall, precision, color='blue', lw=2)
    axes[1, 0].set_xlabel('Recall')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_title(f'{model_name} - Precision-Recall Curve')
    
    # Prediction Distribution
    axes[1, 1].hist(y_prob[y_true == 0], bins=30, alpha=0.7, label='Retained', color='green')
    axes[1, 1].hist(y_prob[y_true == 1], bins=30, alpha=0.7, label='Churned', color='red')
    axes[1, 1].set_xlabel('Predicted Probability')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title(f'{model_name} - Prediction Distribution')
    axes[1, 1].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logging.info(f"Model performance plot saved to {save_path}")
    
    plt.show()

def calculate_business_metrics(y_true: np.ndarray, y_prob: np.ndarray, 
                             customer_lifetime_value: float = 1200.0, 
                             retention_cost: float = 50.0,
                             intervention_success_rate: float = 0.4) -> Dict[str, Dict]:
    """Calculate business impact metrics for different probability thresholds"""
    thresholds = [0.3, 0.5, 0.7, 0.8]
    results = {}
    
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        
        # Calculate confusion matrix components
        tp = np.sum((y_true == 1) & (y_pred == 1))  # True positives
        fp = np.sum((y_true == 0) & (y_pred == 1))  # False positives
        tn = np.sum((y_true == 0) & (y_pred == 0))  # True negatives
        fn = np.sum((y_true == 1) & (y_pred == 0))  # False negatives
        
        # Business calculations
        total_interventions = tp + fp
        successful_interventions = tp * intervention_success_rate
        
        # Revenue calculations
        revenue_saved = successful_interventions * customer_lifetime_value
        intervention_costs = total_interventions * retention_cost
        missed_revenue = fn * customer_lifetime_value  # Missed churners
        
        net_benefit = revenue_saved - intervention_costs
        roi = (net_benefit / intervention_costs * 100) if intervention_costs > 0 else 0
        
        results[f'threshold_{threshold}'] = {
            'threshold': threshold,
            'true_positives': int(tp),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'total_interventions': int(total_interventions),
            'successful_interventions': successful_interventions,
            'revenue_saved': revenue_saved,
            'intervention_costs': intervention_costs,
            'missed_revenue': missed_revenue,
            'net_benefit': net_benefit,
            'roi_percentage': roi
        }
    
    return results

def generate_model_report(model, X_test: pd.DataFrame, y_test: pd.Series, 
                         model_name: str = "Model") -> Dict[str, Any]:
    """Generate comprehensive model evaluation report"""
    from sklearn.metrics import classification_report
    
    logger = logging.getLogger(__name__)
    
    # Get predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    # Basic metrics
    metrics = model.evaluate(X_test, y_test)
    
    # Classification report
    class_report = classification_report(y_test, y_pred, output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Business metrics
    business_metrics = calculate_business_metrics(y_test.values, y_prob)
    
    # Feature importance (if available)
    feature_importance = None
    if hasattr(model, 'get_feature_importance') and model.get_feature_importance() is not None:
        feature_importance = model.get_feature_importance().to_dict('records')
    
    report = {
        'model_name': model_name,
        'model_type': getattr(model, 'model_type', 'Unknown'),
        'test_samples': len(X_test),
        'metrics': metrics,
        'classification_report': class_report,
        'confusion_matrix': cm.tolist(),
        'business_metrics': business_metrics,
        'feature_importance': feature_importance
    }
    
    logger.info(f"Generated comprehensive report for {model_name}")
    return report

def save_predictions_to_csv(predictions: List[Dict], filename: str, include_timestamp: bool = True):
    """Save predictions to CSV file with optional timestamp"""
    import datetime
    
    df_predictions = pd.DataFrame(predictions)
    
    if include_timestamp:
        df_predictions['prediction_timestamp'] = datetime.datetime.now().isoformat()
    
    df_predictions.to_csv(filename, index=False)
    logging.info(f"Predictions saved to {filename}")

def create_interactive_dashboard_data(model_report: Dict) -> Dict:
    """Create data structure for interactive dashboard"""
    dashboard_data = {
        'model_performance': {
            'accuracy': model_report['metrics']['accuracy'],
            'precision': model_report['metrics']['precision'],
            'recall': model_report['metrics']['recall'],
            'f1_score': model_report['metrics']['f1_score'],
            'roc_auc': model_report['metrics']['roc_auc']
        },
        'business_impact': {},
        'feature_importance': model_report.get('feature_importance', [])
    }
    
    # Extract business metrics for each threshold
    for threshold_key, metrics in model_report.get('business_metrics', {}).items():
        threshold = metrics['threshold']
        dashboard_data['business_impact'][str(threshold)] = {
            'roi': metrics['roi_percentage'],
            'net_benefit': metrics['net_benefit'],
            'interventions': metrics['total_interventions'],
            'precision': metrics['precision'],
            'recall': metrics['recall']
        }
    
    return dashboard_data

def validate_input_data(data: Dict, required_fields: List[str]) -> Dict[str, Any]:
    """Validate input data for predictions"""
    validation_result = {
        'is_valid': True,
        'missing_fields': [],
        'invalid_values': [],
        'warnings': []
    }
    
    # Check for missing required fields
    for field in required_fields:
        if field not in data or data[field] is None:
            validation_result['missing_fields'].append(field)
    
    # Check for invalid values
    if 'tenure' in data and data['tenure'] is not None:
        if data['tenure'] < 0 or data['tenure'] > 100:
            validation_result['invalid_values'].append('tenure: must be between 0 and 100')
    
    if 'monthly_charges' in data and data['monthly_charges'] is not None:
        if data['monthly_charges'] < 0 or data['monthly_charges'] > 200:
            validation_result['invalid_values'].append('monthly_charges: must be between 0 and 200')
    
    # Set overall validity
    if validation_result['missing_fields'] or validation_result['invalid_values']:
        validation_result['is_valid'] = False
    
    return validation_result

# Logging utility
def setup_detailed_logging(log_file: str = 'logs/churn_prediction.log'):
    """Setup detailed logging configuration"""
    import os
    
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    # Set specific log levels for different modules
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('sklearn').setLevel(logging.WARNING)
    
    logger = logging.getLogger(__name__)
    logger.info("Detailed logging configured successfully")
    
    return logger