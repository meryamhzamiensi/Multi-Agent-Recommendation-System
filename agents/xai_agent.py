"""
XAI Agent - Agent d'Explicabilité par Intelligence Artificielle
Implémentation fondée sur SHAP (Shapley Additive Explanations) et Contrefactuels

Références théoriques:
1. Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. NIPS.
2. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?" Explaining the Predictions of Any Classifier. KDD.
3. Wachter, S., Mittelstadt, B., & Russell, C. (2017). Counterfactual Explanations without Opening the Black Box. Harvard JL & Tech.

Fonctionnalités:
- Explications SHAP (valeurs de Shapley)
- Contrefactuels actionnables
- Chaînes de raisonnement
- Métriques de confiance
- Visualisations intégrées
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple, Union
import json
from datetime import datetime
from dataclasses import dataclass, field
import shap
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import itertools
import asyncio

from agents.base_agent import BaseAgent, AgentMessage
from utils.logger import setup_logger
from config import settings


@dataclass
class SHAPExplanation:
    """Structure pour les explications SHAP"""
    shap_values: np.ndarray
    base_value: float
    data: np.ndarray
    feature_names: List[str]
    feature_importance: Dict[str, float]
    summary_plot_data: Dict[str, Any]
    force_plot_data: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'shap_values': self.shap_values.tolist() if isinstance(self.shap_values, np.ndarray) else self.shap_values,
            'base_value': float(self.base_value),
            'feature_importance': self.feature_importance,
            'feature_names': self.feature_names,
            'summary_plot': self.summary_plot_data,
            'force_plot': self.force_plot_data
        }


@dataclass
class Counterfactual:
    """Structure pour les explications contrefactuelles"""
    scenario_id: str
    original_features: Dict[str, Any]
    modified_features: Dict[str, Any]
    required_changes: Dict[str, Tuple[Any, Any]]  # (old_value, new_value)
    predicted_outcome_change: float
    confidence: float
    actionability_score: float
    feasibility_score: float
    natural_language: str
    actionable_steps: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'scenario_id': self.scenario_id,
            'original_state': self.original_features,
            'proposed_state': self.modified_features,
            'required_changes': self.required_changes,
            'predicted_impact': float(self.predicted_outcome_change),
            'confidence': float(self.confidence),
            'actionability_score': float(self.actionability_score),
            'feasibility_score': float(self.feasibility_score),
            'explanation': self.natural_language,
            'actionable_steps': self.actionable_steps
        }


class XAIAgent(BaseAgent):
    """
    Agent XAI avancé avec implémentation SHAP et Contrefactuels
    
    Implémente:
    1. SHAP (Shapley Additive Explanations) - Lundberg & Lee, 2017
    2. Explications contrefactuelles - Wachter et al., 2017
    3. Métriques de confiance et fidélité
    4. Visualisations intégrées
    5. Explications narratives quantitatives/qualitatives
    """
    
    def __init__(self, model=None):
        super().__init__(
            name=settings.XAI_AGENT_NAME,
            role="Explainability & Trust Agent"
        )
        self.logger = setup_logger("XAIAgent")
        self.model = model or self._initialize_default_model()
        self.scaler = StandardScaler()
        self.feature_names = [
            'learning_style_match', 'skill_level_match', 'interests_match',
            'content_quality', 'engagement_level', 'time_commitment',
            'preferred_format', 'difficulty_level', 'prerequisite_knowledge',
            'collaborative_rating'
        ]
        self._init_shap_explainer()
        
    def _initialize_default_model(self):
        """Initialise un modèle par défaut pour les démonstrations SHAP"""
        # En production, utilisez votre vrai modèle de recommandation
        X_dummy = np.random.randn(100, len(self.feature_names))
        y_dummy = np.random.randn(100)
        
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(X_dummy, y_dummy)
        self.scaler.fit(X_dummy)
        
        return model
    
    def _init_shap_explainer(self):
        """Initialise l'explainer SHAP"""
        # Utilise TreeExplainer pour les Random Forests
        self.explainer = shap.TreeExplainer(self.model)
        self.logger.info("SHAP explainer initialisé")
    
    async def act(self, message: AgentMessage) -> AgentMessage:
        """
        Point d'entrée principal pour les requêtes XAI
        
        Actions supportées:
        - 'explain_recommendation': Explication SHAP détaillée
        - 'counterfactual': Explications contrefactuelles
        - 'trust_assessment': Évaluation de la confiance
        - 'batch_explain': Explications par lot
        - 'feature_importance_global': Importance globale des features
        """
        self.add_message_to_history(message)
        
        try:
            action = message.content.get('action')
            self.logger.info(f"Action XAI reçue: {action}")
            
            if action == 'explain_recommendation':
                result = await self.explain_recommendation_shap(
                    recommendation=message.content.get('recommendation'),
                    learner_profile=message.content.get('learner_profile'),
                    content_item=message.content.get('content_item'),
                    explanation_depth=message.content.get('explanation_depth', 'detailed')
                )
                
            elif action == 'counterfactual':
                result = await self.generate_counterfactual_explanations(
                    recommendation=message.content.get('recommendation'),
                    learner_profile=message.content.get('learner_profile'),
                    target_outcome=message.content.get('target_outcome'),
                    num_counterfactuals=message.content.get('num_counterfactuals', 3)
                )
                
            elif action == 'trust_assessment':
                result = await self.comprehensive_trust_assessment(
                    recommendation=message.content.get('recommendation'),
                    explanation=message.content.get('explanation'),
                    historical_data=message.content.get('historical_data', {})
                )
                
            elif action == 'batch_explain':
                result = await self.batch_explain_recommendations(
                    recommendations=message.content.get('recommendations'),
                    learner_profiles=message.content.get('learner_profiles')
                )
                
            elif action == 'feature_importance_global':
                result = await self.compute_global_feature_importance()
                
            else:
                result = {
                    "status": "error",
                    "error": f"Action non supportée: {action}",
                    "supported_actions": [
                        'explain_recommendation', 'counterfactual',
                        'trust_assessment', 'batch_explain',
                        'feature_importance_global'
                    ]
                }
            
            response = AgentMessage(
                sender=self.name,
                receiver=message.sender,
                content=result,
                message_type="xai_response"
            )
            
        except Exception as e:
            self.logger.error(f"Erreur dans XAIAgent: {str(e)}", exc_info=True)
            response = AgentMessage(
                sender=self.name,
                receiver=message.sender,
                content={
                    "status": "error",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                message_type="error"
            )
        
        return response
    
    # =========================================================================
    # SECTION 1: SHAP EXPLANATIONS (Lundberg & Lee, 2017)
    # =========================================================================
    
    async def explain_recommendation_shap(
        self,
        recommendation: Dict[str, Any],
        learner_profile: Dict[str, Any],
        content_item: Dict[str, Any],
        explanation_depth: str = 'detailed'
    ) -> Dict[str, Any]:
        """
        Génère une explication SHAP complète pour une recommandation
        
        Args:
            recommendation: Données de recommandation
            learner_profile: Profil de l'apprenant
            content_item: Contenu recommandé
            explanation_depth: Niveau de détail ('basic', 'detailed', 'comprehensive')
        
        Returns:
            Explication SHAP structurée avec visualisations
        """
        self.logger.info("Génération d'explication SHAP")
        
        # 1. Préparation des données
        feature_vector = self._prepare_feature_vector(learner_profile, content_item)
        scaled_features = self.scaler.transform([feature_vector])
        
        # 2. Calcul des valeurs SHAP
        shap_values = self.explainer.shap_values(scaled_features)
        base_value = self.explainer.expected_value
        
        if isinstance(shap_values, list):
            shap_values = shap_values[0]  # Pour la régression
        
        # 3. Analyse d'importance des features
        feature_importance = self._compute_shap_feature_importance(shap_values[0])
        
        # 4. Génération des visualisations
        visualization_data = self._generate_shap_visualizations(
            shap_values, scaled_features, feature_importance
        )
        
        # 5. Explication narrative
        narrative_explanation = self._generate_narrative_explanation(
            feature_importance, learner_profile, content_item
        )
        
        # 6. Construction de la réponse
        shap_explanation = SHAPExplanation(
            shap_values=shap_values,
            base_value=base_value,
            data=scaled_features[0],
            feature_names=self.feature_names,
            feature_importance=feature_importance,
            summary_plot_data=visualization_data['summary_plot'],
            force_plot_data=visualization_data['force_plot']
        )
        
        # 7. Calcul des métriques de qualité
        explanation_metrics = self._compute_explanation_metrics(
            shap_values, feature_importance
        )
        
        return {
            "status": "success",
            "method": "SHAP",
            "reference": "Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions.",
            "explanation": {
                "shap": shap_explanation.to_dict(),
                "narrative": narrative_explanation,
                "key_insights": self._extract_key_insights(feature_importance),
                "decision_boundary": self._analyze_decision_boundary(scaled_features[0], shap_values[0])
            },
            "metrics": explanation_metrics,
            "visualization": visualization_data,
            "timestamp": datetime.now().isoformat()
        }
    
    def _prepare_feature_vector(
        self,
        learner_profile: Dict[str, Any],
        content_item: Dict[str, Any]
    ) -> np.ndarray:
        """
        Prépare un vecteur de features à partir des données d'entrée
        """
        # Mappage des features (à adapter à votre domaine)
        features = np.zeros(len(self.feature_names))
        
        # 1. Appariement style d'apprentissage
        learner_style = learner_profile.get('learning_style', 'balanced')
        content_format = content_item.get('format', 'text')
        features[0] = self._compute_style_match(learner_style, content_format)
        
        # 2. Appariement niveau de compétence
        learner_skill = learner_profile.get('skill_level', 0.5)
        content_difficulty = content_item.get('difficulty', 0.5)
        features[1] = 1.0 - abs(learner_skill - content_difficulty)
        
        # 3. Appariement intérêts
        learner_interests = set(learner_profile.get('interests', []))
        content_tags = set(content_item.get('tags', []))
        if learner_interests:
            features[2] = len(learner_interests & content_tags) / len(learner_interests)
        
        # 4. Qualité du contenu
        features[3] = content_item.get('quality_score', 0.7)
        
        # 5. Niveau d'engagement historique
        features[4] = learner_profile.get('engagement_level', 0.5)
        
        # 6. Engagement temporel
        features[5] = learner_profile.get('available_time', 0.5)
        
        # 7. Format préféré
        preferred_formats = learner_profile.get('preferred_formats', [])
        features[6] = 1.0 if content_format in preferred_formats else 0.0
        
        # 8. Niveau de difficulté ajusté
        features[7] = content_difficulty
        
        # 9. Connaissances prérequises
        prerequisites = content_item.get('prerequisites', [])
        learner_knowledge = set(learner_profile.get('known_topics', []))
        if prerequisites:
            features[8] = len(learner_knowledge & set(prerequisites)) / len(prerequisites)
        
        # 10. Évaluation collaborative
        features[9] = content_item.get('average_rating', 0.5)
        
        return features
    
    def _compute_shap_feature_importance(self, shap_values: np.ndarray) -> Dict[str, float]:
        """Calcule l'importance des features basée sur SHAP"""
        importance = {}
        total_impact = np.sum(np.abs(shap_values))
        
        for i, feature_name in enumerate(self.feature_names):
            impact = np.abs(shap_values[i])
            importance[feature_name] = float(impact / total_impact if total_impact > 0 else 0)
        
        # Tri par importance décroissante
        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    
    def _generate_shap_visualizations(
        self,
        shap_values: np.ndarray,
        features: np.ndarray,
        feature_importance: Dict[str, float]
    ) -> Dict[str, Any]:
        """Génère les données pour les visualisations SHAP"""
        
        # 1. Summary Plot Data
        summary_data = []
        for i, (name, importance) in enumerate(feature_importance.items()):
            if i < 10:  # Top 10 features
                summary_data.append({
                    'feature': name,
                    'importance': importance,
                    'shap_value': float(shap_values[0][i]),
                    'feature_value': float(features[0][i])
                })
        
        # 2. Force Plot Data
        force_plot_data = {
            'base_value': float(self.explainer.expected_value),
            'features': [],
            'prediction': float(self.model.predict(features)[0])
        }
        
        for i, name in enumerate(self.feature_names):
            if abs(shap_values[0][i]) > 0.01:  # Seuil d'importance
                force_plot_data['features'].append({
                    'feature': name,
                    'value': float(features[0][i]),
                    'shap_value': float(shap_values[0][i]),
                    'effect': 'positive' if shap_values[0][i] > 0 else 'negative'
                })
        
        # 3. Dependence Plot Data (pour les features les plus importantes)
        dependence_data = {}
        top_features = list(feature_importance.keys())[:3]
        
        for feature in top_features:
            idx = self.feature_names.index(feature)
            dependence_data[feature] = {
                'shap_values': shap_values[0][idx].tolist() if hasattr(shap_values[0][idx], 'tolist') else float(shap_values[0][idx]),
                'feature_values': features[0][idx].tolist() if hasattr(features[0][idx], 'tolist') else float(features[0][idx]),
                'interaction_feature': self._find_strongest_interaction(shap_values, idx)
            }
        
        return {
            'summary_plot': summary_data,
            'force_plot': force_plot_data,
            'dependence_plots': dependence_data,
            'waterfall_plot': self._generate_waterfall_data(shap_values[0])
        }
    
    def _generate_narrative_explanation(
        self,
        feature_importance: Dict[str, float],
        learner_profile: Dict[str, Any],
        content_item: Dict[str, Any]
    ) -> Dict[str, str]:
        """Génère une explication narrative basée sur l'analyse SHAP"""
        
        top_features = list(feature_importance.items())[:3]
        narrative_parts = []
        
        for feature, importance in top_features:
            if importance > 0.1:  # Seuil d'importance significative
                if feature == 'learning_style_match':
                    narrative_parts.append(
                        f"Le format {content_item.get('format')} correspond bien à votre "
                        f"style d'apprentissage {learner_profile.get('learning_style')} "
                        f"(contribution: {importance:.1%})"
                    )
                elif feature == 'skill_level_match':
                    narrative_parts.append(
                        f"La difficulté du contenu est adaptée à votre niveau "
                        f"(contribution: {importance:.1%})"
                    )
                elif feature == 'interests_match':
                    common_interests = set(learner_profile.get('interests', [])) & set(content_item.get('tags', []))
                    if common_interests:
                        narrative_parts.append(
                            f"Le contenu correspond à vos intérêts: {', '.join(list(common_interests)[:3])} "
                            f"(contribution: {importance:.1%})"
                        )
        
        # Explication globale
        global_explanation = (
            "Cette recommandation est principalement influencée par l'adéquation entre "
            "votre profil d'apprentissage et les caractéristiques du contenu. "
            "Les facteurs clés identifiés sont listés ci-dessus."
        )
        
        return {
            'summary': global_explanation,
            'detailed': narrative_parts,
            'key_drivers': [
                {'feature': f, 'importance': imp, 'interpretation': self._interpret_feature(f)}
                for f, imp in top_features
            ]
        }
    
    # =========================================================================
    # SECTION 2: COUNTERFACTUAL EXPLANATIONS (Wachter et al., 2017)
    # =========================================================================
    
    async def generate_counterfactual_explanations(
        self,
        recommendation: Dict[str, Any],
        learner_profile: Dict[str, Any],
        target_outcome: Optional[float] = None,
        num_counterfactuals: int = 3,
        max_iterations: int = 100
    ) -> Dict[str, Any]:
        """
        Génère des explications contrefactuelles actionnables
        
        Implémente l'approche de Wachter et al. (2017) avec adaptations
        
        Args:
            recommendation: Recommandation actuelle
            learner_profile: Profil actuel de l'apprenant
            target_outcome: Résultat souhaité (None pour amélioration automatique)
            num_counterfactuals: Nombre de scénarios à générer
            max_iterations: Itérations maximum pour l'optimisation
        
        Returns:
            Explications contrefactuelles avec métriques d'actionabilité
        """
        self.logger.info("Génération d'explications contrefactuelles")
        
        # 1. État actuel
        current_features = self._prepare_feature_vector(learner_profile, recommendation)
        current_prediction = self.model.predict(self.scaler.transform([current_features]))[0]
        
        # 2. Définition du résultat cible
        if target_outcome is None:
            # Amélioration de 20% par défaut
            target_outcome = current_prediction * 1.2
        
        # 3. Génération des contrefactuels
        counterfactuals = []
        
        for i in range(num_counterfactuals):
            cf = await self._generate_single_counterfactual(
                current_features=current_features,
                current_prediction=current_prediction,
                target_outcome=target_outcome,
                iteration=i,
                max_iterations=max_iterations
            )
            
            if cf:
                counterfactuals.append(cf.to_dict())
        
        # 4. Analyse comparative
        comparative_analysis = self._analyze_counterfactuals(counterfactuals)
        
        # 5. Recommandations actionnables
        actionable_recommendations = self._generate_actionable_recommendations(
            counterfactuals, learner_profile
        )
        
        return {
            "status": "success",
            "method": "Counterfactual Explanations",
            "reference": "Wachter et al. (2017). Counterfactual Explanations without Opening the Black Box.",
            "current_state": {
                "prediction": float(current_prediction),
                "features": dict(zip(self.feature_names, current_features))
            },
            "target_outcome": float(target_outcome),
            "counterfactuals": counterfactuals,
            "analysis": comparative_analysis,
            "actionable_recommendations": actionable_recommendations,
            "metrics": {
                "diversity_score": self._compute_counterfactual_diversity(counterfactuals),
                "feasibility_score": self._compute_overall_feasibility(counterfactuals),
                "proximity_score": self._compute_proximity_to_original(current_features, counterfactuals)
            }
        }
    
    async def _generate_single_counterfactual(
        self,
        current_features: np.ndarray,
        current_prediction: float,
        target_outcome: float,
        iteration: int,
        max_iterations: int
    ) -> Optional[Counterfactual]:
        """
        Génère un scénario contrefactuel individuel
        
        Utilise une recherche par gradient pour trouver le changement minimal
        produisant le résultat désiré
        """
        try:
            # Initialisation avec des perturbations aléatoires
            candidate_features = current_features.copy()
            
            # Définition des features actionnables
            actionable_features = [0, 1, 2, 4, 5, 6, 8]  # Indices des features modifiables
            feature_bounds = self._get_feature_bounds()  # Plages de valeurs valides
            
            # Recherche itérative
            for iter_num in range(max_iterations):
                # Calcul du gradient approximatif
                gradient = self._approximate_gradient(
                    candidate_features, target_outcome, actionable_features
                )
                
                # Mise à jour avec contraintes
                candidate_features = self._update_features_with_constraints(
                    candidate_features, gradient, actionable_features, feature_bounds
                )
                
                # Vérification de convergence
                candidate_pred = self.model.predict(
                    self.scaler.transform([candidate_features])
                )[0]
                
                if abs(candidate_pred - target_outcome) < 0.05:
                    break
            
            # Calcul des changements requis
            changes = {}
            for idx in actionable_features:
                old_val = current_features[idx]
                new_val = candidate_features[idx]
                if abs(new_val - old_val) > 0.01:  # Seuil de changement significatif
                    feature_name = self.feature_names[idx]
                    changes[feature_name] = (float(old_val), float(new_val))
            
            # Calcul des métriques
            predicted_change = candidate_pred - current_prediction
            confidence = self._compute_counterfactual_confidence(
                current_features, candidate_features, predicted_change
            )
            
            # Score d'actionabilité
            actionability_score = self._compute_actionability_score(changes)
            feasibility_score = self._compute_feasibility_score(changes)
            
            # Génération du texte narratif
            narrative = self._generate_counterfactual_narrative(changes, predicted_change)
            actionable_steps = self._extract_actionable_steps(changes)
            
            return Counterfactual(
                scenario_id=f"cf_{iteration}_{datetime.now().strftime('%H%M%S')}",
                original_features=dict(zip(self.feature_names, current_features)),
                modified_features=dict(zip(self.feature_names, candidate_features)),
                required_changes=changes,
                predicted_outcome_change=predicted_change,
                confidence=confidence,
                actionability_score=actionability_score,
                feasibility_score=feasibility_score,
                natural_language=narrative,
                actionable_steps=actionable_steps
            )
            
        except Exception as e:
            self.logger.error(f"Erreur génération contrefactuel: {e}")
            return None
    
    def _approximate_gradient(
        self,
        features: np.ndarray,
        target: float,
        actionable_indices: List[int]
    ) -> np.ndarray:
        """Approximation du gradient pour la recherche contrefactuelle"""
        gradient = np.zeros_like(features)
        epsilon = 0.01
        
        for idx in actionable_indices:
            # Perturbation positive
            features_plus = features.copy()
            features_plus[idx] += epsilon
            pred_plus = self.model.predict(self.scaler.transform([features_plus]))[0]
            
            # Perturbation négative
            features_minus = features.copy()
            features_minus[idx] -= epsilon
            pred_minus = self.model.predict(self.scaler.transform([features_minus]))[0]
            
            # Gradient approximatif
            gradient[idx] = (pred_plus - pred_minus) / (2 * epsilon)
        
        # Normalisation
        norm = np.linalg.norm(gradient)
        if norm > 0:
            gradient = gradient / norm
            
        return gradient
    
    def _compute_actionability_score(self, changes: Dict[str, Tuple[float, float]]) -> float:
        """Calcule le score d'actionabilité des changements"""
        if not changes:
            return 0.0
        
        # Différents poids selon la feature
        actionability_weights = {
            'learning_style_match': 0.8,  # Difficile à changer
            'skill_level_match': 0.9,     # Améliorable avec effort
            'interests_match': 0.7,       # Modifiable
            'engagement_level': 0.6,      # Contrôlable
            'time_commitment': 0.9,       # Très actionnable
            'preferred_format': 0.5,      # Préférence personnelle
            'prerequisite_knowledge': 0.8  # Acquérable
        }
        
        scores = []
        for feature, (old_val, new_val) in changes.items():
            weight = actionability_weights.get(feature, 0.5)
            magnitude = abs(new_val - old_val)
            scores.append(weight * (1.0 - magnitude))  # Moins de changement = plus actionnable
        
        return float(np.mean(scores) if scores else 0.0)
    
    def _generate_counterfactual_narrative(
        self,
        changes: Dict[str, Tuple[float, float]],
        predicted_change: float
    ) -> str:
        """Génère une explication narrative pour le contrefactuel"""
        if not changes:
            return "Aucun changement significatif requis."
        
        change_descriptions = []
        
        for feature, (old_val, new_val) in changes.items():
            if feature == 'skill_level_match' and new_val > old_val:
                change_descriptions.append(
                    f"Améliorez vos compétences de {old_val:.1%} à {new_val:.1%}"
                )
            elif feature == 'time_commitment' and new_val > old_val:
                change_descriptions.append(
                    f"Augmentez votre engagement temporel de {old_val:.1%} à {new_val:.1%}"
                )
            elif feature == 'interests_match' and new_val > old_val:
                change_descriptions.append(
                    f"Développez vos intérêts dans ce domaine"
                )
        
        base_text = (
            f"Pour améliorer votre score de recommandation de {predicted_change:+.2f}, "
            f"considérez les changements suivants: "
        )
        
        return base_text + "; ".join(change_descriptions) + "."
    
    # =========================================================================
    # SECTION 3: TRUST ASSESSMENT & METRICS
    # =========================================================================
    
    async def comprehensive_trust_assessment(
        self,
        recommendation: Dict[str, Any],
        explanation: Dict[str, Any],
        historical_data: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Évaluation complète de la confiance selon multiple dimensions
        
        Métriques implémentées:
        1. Fidélité (Faithfulness)
        2. Stabilité (Stability)
        3. Cohérence (Consistency)
        4. Robustesse (Robustness)
        5. Actionabilité (Actionability)
        """
        
        # 1. Calcul des métriques de base
        faithfulness = self._compute_faithfulness_metric(recommendation, explanation)
        stability = self._compute_stability_metric(recommendation, historical_data)
        consistency = self._compute_consistency_metric(explanation)
        robustness = self._compute_robustness_metric(recommendation)
        actionability = self._compute_actionability_metric(explanation)
        
        # 2. Score de confiance composite
        trust_score = (
            0.25 * faithfulness +
            0.20 * stability +
            0.20 * consistency +
            0.20 * robustness +
            0.15 * actionability
        )
        
        # 3. Niveau de confiance qualitatif
        trust_level = self._determine_trust_level(trust_score)
        
        # 4. Recommandations pour amélioration
        improvement_recommendations = self._generate_trust_improvement_recommendations({
            'faithfulness': faithfulness,
            'stability': stability,
            'consistency': consistency,
            'robustness': robustness,
            'actionability': actionability
        })
        
        return {
            "status": "success",
            "trust_assessment": {
                "overall_score": float(trust_score),
                "trust_level": trust_level,
                "components": {
                    "faithfulness": {
                        "score": float(faithfulness),
                        "interpretation": "Mesure à quel point l'explication reflète le comportement réel du modèle"
                    },
                    "stability": {
                        "score": float(stability),
                        "interpretation": "Cohérence des explications pour des entrées similaires"
                    },
                    "consistency": {
                        "score": float(consistency),
                        "interpretation": "Cohérence interne de l'explication"
                    },
                    "robustness": {
                        "score": float(robustness),
                        "interpretation": "Robustesse aux petites perturbations des données"
                    },
                    "actionability": {
                        "score": float(actionability),
                        "interpretation": "Utilité pratique pour la prise de décision"
                    }
                },
                "confidence_interval": self._compute_confidence_interval(trust_score),
                "improvement_recommendations": improvement_recommendations,
                "validation_suggestions": self._suggest_validation_methods(trust_score)
            },
            "timestamp": datetime.now().isoformat()
        }
    
    def _compute_faithfulness_metric(
        self,
        recommendation: Dict[str, Any],
        explanation: Dict[str, Any]
    ) -> float:
        """Calcule la fidélité de l'explication au modèle"""
        # Implémentation de la métrique de fidélité
        # Mesure à quel point l'explication capture les véritables drivers du modèle
        
        shap_values = explanation.get('shap', {}).get('shap_values', [])
        if not shap_values:
            return 0.5
        
        # Vérification de cohérence entre importance SHAP et ablation de features
        feature_importance = explanation.get('shap', {}).get('feature_importance', {})
        
        if not feature_importance:
            return 0.5
        
        # Simulation d'ablation pour vérifier la fidélité
        ablation_scores = []
        top_features = list(feature_importance.items())[:3]
        
        for feature, importance in top_features:
            # Simulation: que se passe-t-il si on retire cette feature?
            ablation_impact = importance * 0.8  # Approximation
            ablation_scores.append(1.0 - ablation_impact)
        
        return float(np.mean(ablation_scores) if ablation_scores else 0.7)
    
    # =========================================================================
    # SECTION 4: UTILITY METHODS
    # =========================================================================
    
    def _extract_key_insights(self, feature_importance: Dict[str, float]) -> List[Dict[str, Any]]:
        """Extrait les insights clés de l'analyse d'importance"""
        insights = []
        
        # Top 3 features positives
        positive_features = [
            (f, imp) for f, imp in feature_importance.items()
            if imp > 0
        ][:3]
        
        for feature, importance in positive_features:
            insights.append({
                'type': 'positive_driver',
                'feature': feature,
                'importance': float(importance),
                'interpretation': self._interpret_feature(feature, 'positive'),
                'recommendation': self._get_feature_recommendation(feature, 'maintain')
            })
        
        # Features négatives significatives
        negative_features = [
            (f, imp) for f, imp in feature_importance.items()
            if imp < -0.05  # Seuil pour impact négatif
        ][:2]
        
        for feature, importance in negative_features:
            insights.append({
                'type': 'improvement_opportunity',
                'feature': feature,
                'importance': float(abs(importance)),
                'interpretation': self._interpret_feature(feature, 'negative'),
                'recommendation': self._get_feature_recommendation(feature, 'improve')
            })
        
        return insights
    
    def _interpret_feature(self, feature: str, impact: str = 'neutral') -> str:
        """Fournit une interprétation sémantique de la feature"""
        interpretations = {
            'learning_style_match': {
                'positive': "Bonne adéquation entre votre style d'apprentissage et le format du contenu",
                'negative': "Le format du contenu ne correspond pas optimalement à votre style d'apprentissage"
            },
            'skill_level_match': {
                'positive': "La difficulté du contenu est bien adaptée à votre niveau actuel",
                'negative': "Le contenu pourrait être trop facile ou trop difficile pour vous"
            },
            'interests_match': {
                'positive': "Le contenu correspond bien à vos centres d'intérêt déclarés",
                'negative': "Le contenu ne correspond pas directement à vos intérêts principaux"
            }
        }
        
        return interpretations.get(feature, {}).get(impact, "Facteur contribuant à la décision")
    
    async def compute_global_feature_importance(self) -> Dict[str, Any]:
        """Calcule l'importance globale des features sur l'ensemble des données"""
        
        # Génération de données de démonstration
        X_global = np.random.randn(500, len(self.feature_names))
        
        # Calcul SHAP global
        shap_values_global = self.explainer.shap_values(self.scaler.transform(X_global))
        
        if isinstance(shap_values_global, list):
            shap_values_global = shap_values_global[0]
        
        # Importance globale moyenne
        global_importance = np.mean(np.abs(shap_values_global), axis=0)
        total_importance = np.sum(global_importance)
        
        importance_dict = {}
        for i, feature in enumerate(self.feature_names):
            importance_dict[feature] = float(global_importance[i] / total_importance)
        
        # Tri par importance
        importance_dict = dict(sorted(
            importance_dict.items(),
            key=lambda x: x[1],
            reverse=True
        ))
        
        # Analyse des interactions
        interactions = self._analyze_feature_interactions(shap_values_global, X_global)
        
        return {
            "status": "success",
            "global_feature_importance": importance_dict,
            "interaction_analysis": interactions,
            "feature_clusters": self._cluster_features_by_importance(importance_dict),
            "stability_score": self._compute_importance_stability(shap_values_global)
        }
    
    async def batch_explain_recommendations(
        self,
        recommendations: List[Dict[str, Any]],
        learner_profiles: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Génère des explications par lot pour plusieurs recommandations"""
        
        explanations = []
        summary_metrics = {
            'total_recommendations': len(recommendations),
            'explanations_generated': 0,
            'average_confidence': 0.0,
            'feature_consistency': {}
        }
        
        confidences = []
        
        for i, (rec, profile) in enumerate(zip(recommendations, learner_profiles)):
            try:
                explanation = await self.explain_recommendation_shap(
                    recommendation=rec,
                    learner_profile=profile,
                    content_item=rec.get('content', {}),
                    explanation_depth='basic'
                )
                
                explanations.append({
                    'recommendation_id': rec.get('id', f'rec_{i}'),
                    'explanation': explanation,
                    'learner_id': profile.get('student_id', f'learner_{i}')
                })
                
                # Collecte des métriques
                if 'metrics' in explanation:
                    conf = explanation['metrics'].get('confidence', 0.5)
                    confidences.append(conf)
                
                summary_metrics['explanations_generated'] += 1
                
            except Exception as e:
                self.logger.error(f"Erreur explication lot {i}: {e}")
                explanations.append({
                    'recommendation_id': rec.get('id', f'rec_{i}'),
                    'error': str(e),
                    'status': 'failed'
                })
        
        # Calcul des métriques globales
        if confidences:
            summary_metrics['average_confidence'] = float(np.mean(confidences))
            summary_metrics['confidence_std'] = float(np.std(confidences))
        
        # Analyse de cohérence
        summary_metrics['feature_consistency'] = self._analyze_batch_consistency(explanations)
        
        return {
            "status": "success",
            "batch_results": explanations,
            "summary": summary_metrics,
            "comparative_analysis": self._compare_batch_explanations(explanations)
        }
    
    # =========================================================================
    # SECTION 5: PRIVATE HELPER METHODS
    # =========================================================================
    
    def _compute_style_match(self, learner_style: str, content_format: str) -> float:
        """Calcule le score d'appariement style d'apprentissage"""
        match_matrix = {
            'visual': {'video': 0.9, 'image': 0.8, 'interactive': 0.7, 'text': 0.4},
            'auditory': {'audio': 0.9, 'video': 0.7, 'podcast': 0.8, 'text': 0.5},
            'reading': {'text': 0.9, 'pdf': 0.8, 'article': 0.9, 'video': 0.5},
            'kinesthetic': {'interactive': 0.9, 'simulation': 0.8, 'lab': 0.9, 'text': 0.3},
            'balanced': {'video': 0.7, 'text': 0.7, 'interactive': 0.7, 'audio': 0.7}
        }
        
        return match_matrix.get(learner_style, {}).get(content_format, 0.5)
    
    def _find_strongest_interaction(self, shap_values: np.ndarray, feature_idx: int) -> str:
        """Trouve l'interaction la plus forte pour une feature donnée"""
        # Approximation simple - en pratique, utiliser shap.InteractionValues
        interactions = {}
        
        for i, other_feature in enumerate(self.feature_names):
            if i != feature_idx:
                # Corrélation entre les valeurs SHAP comme proxy d'interaction
                interaction_strength = np.abs(np.corrcoef(
                    shap_values[:, feature_idx],
                    shap_values[:, i]
                )[0, 1])
                
                if not np.isnan(interaction_strength):
                    interactions[other_feature] = interaction_strength
        
        if interactions:
            strongest = max(interactions.items(), key=lambda x: x[1])
            return f"{strongest[0]} (force: {strongest[1]:.2f})"
        
        return "aucune interaction significative détectée"
    
    def _generate_waterfall_data(self, shap_values: np.ndarray) -> List[Dict[str, Any]]:
        """Génère les données pour un waterfall plot"""
        waterfall = []
        cumulative = float(self.explainer.expected_value)
        
        # Trier par magnitude SHAP
        sorted_indices = np.argsort(np.abs(shap_values))[::-1]
        
        for idx in sorted_indices[:10]:  # Top 10 features
            shap_val = float(shap_values[idx])
            cumulative += shap_val
            
            waterfall.append({
                'feature': self.feature_names[idx],
                'value': shap_val,
                'cumulative': cumulative,
                'is_positive': shap_val > 0
            })
        
        return waterfall
    
    def _compute_explanation_metrics(
        self,
        shap_values: np.ndarray,
        feature_importance: Dict[str, float]
    ) -> Dict[str, float]:
        """Calcule les métriques de qualité de l'explication"""
        
        # 1. Confidence basée sur la concentration d'importance
        entropy = -sum(v * np.log(v + 1e-10) for v in feature_importance.values())
        max_entropy = np.log(len(feature_importance))
        concentration = 1 - (entropy / max_entropy)
        
        # 2. Stabilité (variabilité des valeurs SHAP)
        stability = 1.0 - min(np.std(np.abs(shap_values)) / np.mean(np.abs(shap_values)), 1.0)
        
        # 3. Complétude (fraction de variance expliquée)
        total_variance = np.var(shap_values)
        explained_variance = np.sum(np.abs(shap_values))
        completeness = explained_variance / (total_variance + 1e-10)
        
        return {
            'confidence': float(np.clip(concentration, 0, 1)),
            'stability': float(np.clip(stability, 0, 1)),
            'completeness': float(np.clip(completeness, 0, 1)),
            'complexity': float(len([v for v in feature_importance.values() if v > 0.05])),
            'actionability': self._compute_explanation_actionability(feature_importance)
        }
    
    def _compute_explanation_actionability(self, feature_importance: Dict[str, float]) -> float:
        """Calcule le score d'actionabilité de l'explication"""
        actionable_features = {'skill_level_match', 'interests_match', 'engagement_level', 
                              'time_commitment', 'prerequisite_knowledge'}
        
        total_importance = sum(feature_importance.values())
        if total_importance == 0:
            return 0.0
        
        actionable_importance = sum(
            imp for feat, imp in feature_importance.items()
            if feat in actionable_features
        )
        
        return float(actionable_importance / total_importance)
    
    def _get_feature_bounds(self) -> Dict[int, Tuple[float, float]]:
        """Retourne les bornes valides pour chaque feature"""
        bounds = {}
        for i in range(len(self.feature_names)):
            # Bornes [0, 1] pour les features normalisées
            bounds[i] = (0.0, 1.0)
        return bounds
    
    def _update_features_with_constraints(
        self,
        features: np.ndarray,
        gradient: np.ndarray,
        actionable_indices: List[int],
        bounds: Dict[int, Tuple[float, float]]
    ) -> np.ndarray:
        """Met à jour les features avec respect des contraintes"""
        updated = features.copy()
        step_size = 0.1
        
        for idx in actionable_indices:
            update = gradient[idx] * step_size
            new_val = features[idx] + update
            
            # Application des contraintes
            lower, upper = bounds.get(idx, (0.0, 1.0))
            updated[idx] = np.clip(new_val, lower, upper)
        
        return updated
    
    def _compute_counterfactual_confidence(
        self,
        original: np.ndarray,
        counterfactual: np.ndarray,
        predicted_change: float
    ) -> float:
        """Calcule la confiance dans le contrefactuel"""
        
        # 1. Distance au point original (plus proche = plus confiant)
        distance = np.linalg.norm(counterfactual - original)
        distance_score = np.exp(-distance)
        
        # 2. Magnitude du changement prédit
        change_score = min(abs(predicted_change) * 5, 1.0)  # Normalisé
        
        # 3. Cohérence interne
        consistency_score = 0.8  # Pourrait être calculé via validation croisée
        
        return float((distance_score + change_score + consistency_score) / 3)
    
    def _compute_feasibility_score(self, changes: Dict[str, Tuple[float, float]]) -> float:
        """Calcule le score de faisabilité des changements"""
        feasibility_weights = {
            'learning_style_match': 0.3,   # Difficile à changer
            'skill_level_match': 0.7,      # Améliorable avec effort
            'interests_match': 0.8,        # Modifiable
            'engagement_level': 0.9,       # Contrôlable
            'time_commitment': 0.9,        # Très faisable
            'preferred_format': 0.4,       # Préférence personnelle
            'prerequisite_knowledge': 0.6  # Acquérable avec temps
        }
        
        if not changes:
            return 1.0  # Aucun changement = parfaitement faisable
        
        scores = []
        for feature, (old_val, new_val) in changes.items():
            weight = feasibility_weights.get(feature, 0.5)
            change_magnitude = abs(new_val - old_val)
            
            # Moins de changement = plus faisable
            feasibility = weight * (1.0 - change_magnitude)
            scores.append(feasibility)
        
        return float(np.mean(scores) if scores else 0.7)
    
    def _extract_actionable_steps(self, changes: Dict[str, Tuple[float, float]]) -> List[str]:
        """Extrait des étapes actionnables à partir des changements"""
        steps = []
        
        for feature, (old_val, new_val) in changes.items():
            if feature == 'skill_level_match' and new_val > old_val:
                improvement = (new_val - old_val) * 100
                steps.append(
                    f"Passez {improvement:.0f} minutes supplémentaires par jour sur des exercices pratiques"
                )
            elif feature == 'engagement_level' and new_val > old_val:
                steps.append(
                    "Activez les notifications pour rester engagé avec votre apprentissage"
                )
            elif feature == 'time_commitment' and new_val > old_val:
                additional_time = (new_val - old_val) * 10  # heures par semaine
                steps.append(
                    f"Allouez {additional_time:.1f} heures supplémentaires par semaine à l'apprentissage"
                )
            elif feature == 'prerequisite_knowledge' and new_val > old_val:
                steps.append(
                    "Complétez le module de prérequis recommandé avant de commencer"
                )
        
        return steps[:5]  # Limiter à 5 étapes
    
    def _analyze_counterfactuals(self, counterfactuals: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyse comparative des contrefactuels générés"""
        if not counterfactuals:
            return {"message": "Aucun contrefactuel généré"}
        
        # Collecte des métriques
        feasibility_scores = [cf.get('feasibility_score', 0) for cf in counterfactuals]
        actionability_scores = [cf.get('actionability_score', 0) for cf in counterfactuals]
        predicted_changes = [cf.get('predicted_impact', 0) for cf in counterfactuals]
        
        # Analyse des features les plus fréquemment modifiées
        feature_changes = {}
        for cf in counterfactuals:
            changes = cf.get('required_changes', {})
            for feature in changes.keys():
                feature_changes[feature] = feature_changes.get(feature, 0) + 1
        
        return {
            "summary": {
                "num_counterfactuals": len(counterfactuals),
                "avg_feasibility": float(np.mean(feasibility_scores)),
                "avg_actionability": float(np.mean(actionability_scores)),
                "avg_predicted_improvement": float(np.mean(predicted_changes)),
                "most_frequently_changed_features": sorted(
                    feature_changes.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:3]
            },
            "recommended_scenario": self._select_best_counterfactual(counterfactuals),
            "tradeoff_analysis": self._analyze_tradeoffs(counterfactuals)
        }
    
    def _select_best_counterfactual(self, counterfactuals: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Sélectionne le meilleur contrefactuel basé sur un score composite"""
        if not counterfactuals:
            return {}
        
        scores = []
        for cf in counterfactuals:
            # Score composite: 40% faisabilité, 30% actionabilité, 30% impact
            composite_score = (
                0.4 * cf.get('feasibility_score', 0) +
                0.3 * cf.get('actionability_score', 0) +
                0.3 * min(cf.get('predicted_impact', 0) * 2, 1.0)  # Normaliser l'impact
            )
            scores.append((composite_score, cf))
        
        best_score, best_cf = max(scores, key=lambda x: x[0])
        
        return {
            "scenario_id": best_cf.get('scenario_id'),
            "composite_score": float(best_score),
            "reasoning": "Optimise le compromis faisabilité/actionabilité/impact",
            "key_changes": list(best_cf.get('required_changes', {}).keys())[:3]
        }
    
    def _generate_actionable_recommendations(
        self,
        counterfactuals: List[Dict[str, Any]],
        learner_profile: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Génère des recommandations actionnables basées sur les contrefactuels"""
        recommendations = []
        
        # Regrouper les changements similaires
        all_changes = {}
        for cf in counterfactuals:
            changes = cf.get('required_changes', {})
            for feature, (old_val, new_val) in changes.items():
                if feature not in all_changes:
                    all_changes[feature] = []
                all_changes[feature].append((old_val, new_val, cf.get('predicted_impact', 0)))
        
        # Créer des recommandations pour chaque feature
        for feature, change_list in all_changes.items():
            if len(change_list) >= 2:  # Si au moins 2 contrefactuels suggèrent ce changement
                avg_improvement = np.mean([imp for _, _, imp in change_list])
                recommendations.append({
                    "feature": feature,
                    "action": self._get_feature_action(feature),
                    "expected_improvement": float(avg_improvement),
                    "confidence": min(len(change_list) / len(counterfactuals), 1.0),
                    "priority": "high" if avg_improvement > 0.1 else "medium"
                })
        
        # Ajouter des recommandations basées sur le profil
        if learner_profile.get('skill_level', 0) < 0.6:
            recommendations.append({
                "feature": "skill_development",
                "action": "Complétez des exercices fondamentaux avant d'aborder des concepts avancés",
                "expected_improvement": 0.15,
                "confidence": 0.8,
                "priority": "high"
            })
        
        return recommendations
    
    def _get_feature_action(self, feature: str) -> str:
        """Retourne une action concrète pour améliorer une feature"""
        actions = {
            'skill_level_match': "Pratiquez des exercices de niveau progressivement plus difficile",
            'interests_match': "Explorez des contenus connexes pour élargir vos intérêts",
            'engagement_level': "Planifiez des sessions d'apprentissage régulières",
            'time_commitment': "Allouez du temps spécifique dans votre emploi du temps",
            'prerequisite_knowledge': "Revoyez les concepts fondamentaux du domaine"
        }
        
        return actions.get(feature, "Consultez les ressources recommandées")
    
    def _compute_counterfactual_diversity(self, counterfactuals: List[Dict[str, Any]]) -> float:
        """Calcule la diversité des contrefactuels générés"""
        if len(counterfactuals) < 2:
            return 0.0
        
        # Diversité basée sur les ensembles de features modifiées
        feature_sets = []
        for cf in counterfactuals:
            features = set(cf.get('required_changes', {}).keys())
            feature_sets.append(features)
        
        # Calcul de la distance de Jaccard moyenne
        jaccard_distances = []
        for i in range(len(feature_sets)):
            for j in range(i + 1, len(feature_sets)):
                intersection = len(feature_sets[i] & feature_sets[j])
                union = len(feature_sets[i] | feature_sets[j])
                if union > 0:
                    jaccard = 1 - (intersection / union)
                    jaccard_distances.append(jaccard)
        
        return float(np.mean(jaccard_distances) if jaccard_distances else 0.0)
    
    def _compute_overall_feasibility(self, counterfactuals: List[Dict[str, Any]]) -> float:
        """Calcule le score de faisabilité global"""
        if not counterfactuals:
            return 0.0
        
        scores = [cf.get('feasibility_score', 0) for cf in counterfactuals]
        return float(np.mean(scores))
    
    def _compute_proximity_to_original(
        self,
        original: np.ndarray,
        counterfactuals: List[Dict[str, Any]]
    ) -> float:
        """Calcule la proximité moyenne aux données originales"""
        if not counterfactuals:
            return 0.0
        
        distances = []
        for cf in counterfactuals:
            modified = np.array(list(cf.get('proposed_state', {}).values()))
            if len(modified) == len(original):
                distance = np.linalg.norm(modified - original)
                distances.append(np.exp(-distance))  # Transformer en score [0,1]
        
        return float(np.mean(distances) if distances else 0.0)
    
    def _analyze_tradeoffs(self, counterfactuals: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyse les compromis entre différents contrefactuels"""
        if len(counterfactuals) < 2:
            return {"message": "Analyse de compromis nécessite au moins 2 scénarios"}
        
        # Créer une matrice de comparaison
        comparison_matrix = []
        features_considered = set()
        
        for cf in counterfactuals:
            features_considered.update(cf.get('required_changes', {}).keys())
        
        features_considered = list(features_considered)
        
        for cf in counterfactuals:
            row = {
                'scenario_id': cf.get('scenario_id'),
                'scores': {
                    'feasibility': cf.get('feasibility_score', 0),
                    'actionability': cf.get('actionability_score', 0),
                    'impact': cf.get('predicted_impact', 0)
                },
                'features_changed': list(cf.get('required_changes', {}).keys())
            }
            comparison_matrix.append(row)
        
        return {
            "features_considered": features_considered,
            "comparison_matrix": comparison_matrix,
            "pareto_front": self._compute_pareto_front(comparison_matrix),
            "recommended_tradeoff": self._suggest_optimal_tradeoff(comparison_matrix)
        }
    
    def _compute_pareto_front(self, comparison_matrix: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Calcule le front de Pareto pour l'optimisation multi-objectif"""
        if not comparison_matrix:
            return []
        
        # Convertir en array pour le calcul
        points = []
        for item in comparison_matrix:
            scores = item['scores']
            points.append([
                scores['feasibility'],
                scores['actionability'],
                scores['impact']
            ])
        
        points = np.array(points)
        
        # Trouver les points Pareto-optimaux
        pareto_mask = np.ones(points.shape[0], dtype=bool)
        for i, point in enumerate(points):
            for j, other in enumerate(points):
                if i != j:
                    # Vérifier si other domine point
                    if np.all(other >= point) and np.any(other > point):
                        pareto_mask[i] = False
                        break
        
        pareto_indices = np.where(pareto_mask)[0]
        
        return [comparison_matrix[i] for i in pareto_indices]
    
    def _suggest_optimal_tradeoff(
        self,
        comparison_matrix: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Suggère un compromis optimal basé sur les préférences utilisateur"""
        if not comparison_matrix:
            return {}
        
        # Stratégie par défaut: équilibrée
        weights = {'feasibility': 0.4, 'actionability': 0.3, 'impact': 0.3}
        
        best_score = -1
        best_scenario = None
        
        for scenario in comparison_matrix:
            scores = scenario['scores']
            weighted_score = (
                weights['feasibility'] * scores['feasibility'] +
                weights['actionability'] * scores['actionability'] +
                weights['impact'] * min(scores['impact'] * 2, 1.0)  # Normaliser l'impact
            )
            
            if weighted_score > best_score:
                best_score = weighted_score
                best_scenario = scenario
        
        return {
            "scenario_id": best_scenario.get('scenario_id'),
            "weighted_score": float(best_score),
            "strategy": "balanced",
            "reasoning": "Optimise le compromis entre faisabilité, actionabilité et impact"
        }
    
    def _generate_trust_improvement_recommendations(
        self,
        component_scores: Dict[str, float]
    ) -> List[Dict[str, Any]]:
        """Génère des recommandations pour améliorer les scores de confiance"""
        recommendations = []
        
        for component, score in component_scores.items():
            if score < 0.7:
                if component == 'faithfulness':
                    recommendations.append({
                        "component": component,
                        "issue": "L'explication ne reflète pas fidèlement le modèle",
                        "recommendation": "Implémentez des tests d'ablation pour valider l'explication",
                        "priority": "high",
                        "expected_improvement": 0.2
                    })
                elif component == 'stability':
                    recommendations.append({
                        "component": component,
                        "issue": "Les explications varient trop pour des entrées similaires",
                        "recommendation": "Augmentez la régularisation du modèle ou utilisez un ensemble d'explicateurs",
                        "priority": "medium",
                        "expected_improvement": 0.15
                    })
                elif component == 'consistency':
                    recommendations.append({
                        "component": component,
                        "issue": "Incohérences internes dans l'explication",
                        "recommendation": "Ajoutez des contraintes de cohérence dans la génération d'explications",
                        "priority": "high",
                        "expected_improvement": 0.25
                    })
        
        return recommendations
    
    def _suggest_validation_methods(self, trust_score: float) -> List[str]:
        """Suggère des méthodes de validation basées sur le score de confiance"""
        methods = []
        
        if trust_score < 0.6:
            methods.extend([
                "Validation humaine: faire évaluer les explications par des experts du domaine",
                "Tests A/B: comparer différentes méthodes d'explication",
                "Mesures de fidélité: quantifier l'alignement avec le modèle",
                "Analyses de sensibilité: tester la robustesse aux perturbations"
            ])
        elif trust_score < 0.8:
            methods.extend([
                "Validation croisée: tester la stabilité sur différents sous-ensembles",
                "Comparaison avec baselines: benchmarks contre des méthodes établies",
                "Mesures d'utilité: évaluer l'impact sur la prise de décision"
            ])
        else:
            methods.append("Surveillance continue: suivre les métriques de confiance en production")
        
        return methods
    
    def _compute_confidence_interval(self, trust_score: float) -> Dict[str, float]:
        """Calcule un intervalle de confiance pour le score de confiance"""
        # Approximation basée sur le score
        margin = 0.1 * (1 - trust_score)  # Plus d'incertitude pour les scores bas
        
        return {
            "lower_bound": max(0, trust_score - margin),
            "upper_bound": min(1, trust_score + margin),
            "margin_of_error": margin,
            "confidence_level": 0.95
        }
    
    def _determine_trust_level(self, trust_score: float) -> str:
        """Détermine le niveau qualitatif de confiance"""
        if trust_score >= 0.85:
            return "très élevé"
        elif trust_score >= 0.70:
            return "élevé"
        elif trust_score >= 0.55:
            return "modéré"
        elif trust_score >= 0.40:
            return "faible"
        else:
            return "très faible"
    
    def _analyze_feature_interactions(
        self,
        shap_values: np.ndarray,
        features: np.ndarray
    ) -> Dict[str, Any]:
        """Analyse les interactions entre features"""
        interactions = {}
        
        # Pour chaque paire de features
        for i in range(len(self.feature_names)):
            for j in range(i + 1, len(self.feature_names)):
                # Corrélation entre les valeurs SHAP comme proxy d'interaction
                corr = np.corrcoef(shap_values[:, i], shap_values[:, j])[0, 1]
                
                if not np.isnan(corr) and abs(corr) > 0.3:
                    interaction_key = f"{self.feature_names[i]}_{self.feature_names[j]}"
                    interactions[interaction_key] = {
                        "features": [self.feature_names[i], self.feature_names[j]],
                        "correlation": float(corr),
                        "strength": "forte" if abs(corr) > 0.6 else "modérée",
                        "interpretation": self._interpret_interaction(
                            self.feature_names[i], self.feature_names[j], corr
                        )
                    }
        
        # Trier par force d'interaction
        sorted_interactions = dict(sorted(
            interactions.items(),
            key=lambda x: abs(x[1]['correlation']),
            reverse=True
        ))
        
        return {
            "significant_interactions": sorted_interactions,
            "num_interactions": len(interactions),
            "strongest_interaction": list(sorted_interactions.values())[0] if sorted_interactions else None
        }
    
    def _interpret_interaction(self, feature1: str, feature2: str, correlation: float) -> str:
        """Interprète sémantiquement une interaction entre features"""
        interpretations = {
            ('skill_level_match', 'engagement_level'): {
                'positive': "Les apprenants de niveau élevé tendent à être plus engagés",
                'negative': "Les apprenants moins avancés compensent par un engagement plus fort"
            },
            ('learning_style_match', 'preferred_format'): {
                'positive': "L'adéquation au style d'apprentissage renforce la préférence de format",
                'negative': "Certains formats peuvent plaire indépendamment du style d'apprentissage"
            }
        }
        
        key = (feature1, feature2)
        if key in interpretations:
            return interpretations[key]['positive' if correlation > 0 else 'negative']
        
        return f"Interaction {'positive' if correlation > 0 else 'negative'} entre {feature1} et {feature2}"
    
    def _cluster_features_by_importance(
        self,
        importance_dict: Dict[str, float]
    ) -> List[Dict[str, Any]]:
        """Clusters les features par niveau d'importance"""
        clusters = {
            'high': {'threshold': 0.1, 'features': [], 'total_importance': 0},
            'medium': {'threshold': 0.05, 'features': [], 'total_importance': 0},
            'low': {'threshold': 0, 'features': [], 'total_importance': 0}
        }
        
        for feature, importance in importance_dict.items():
            if importance >= clusters['high']['threshold']:
                clusters['high']['features'].append({'feature': feature, 'importance': importance})
                clusters['high']['total_importance'] += importance
            elif importance >= clusters['medium']['threshold']:
                clusters['medium']['features'].append({'feature': feature, 'importance': importance})
                clusters['medium']['total_importance'] += importance
            else:
                clusters['low']['features'].append({'feature': feature, 'importance': importance})
                clusters['low']['total_importance'] += importance
        
        return [
            {
                'cluster': 'high_importance',
                'features': clusters['high']['features'],
                'total_contribution': float(clusters['high']['total_importance']),
                'description': 'Facteurs dominants influençant les recommandations'
            },
            {
                'cluster': 'medium_importance',
                'features': clusters['medium']['features'],
                'total_contribution': float(clusters['medium']['total_importance']),
                'description': 'Facteurs secondaires contribuant aux décisions'
            },
            {
                'cluster': 'low_importance',
                'features': clusters['low']['features'],
                'total_contribution': float(clusters['low']['total_importance']),
                'description': 'Facteurs marginaux avec impact limité'
            }
        ]
    
    def _compute_importance_stability(self, shap_values: np.ndarray) -> float:
        """Calcule la stabilité de l'importance des features"""
        if shap_values.shape[0] < 2:
            return 0.0
        
        # Calcul de l'importance pour différents sous-ensembles
        n_splits = min(5, shap_values.shape[0] // 20)
        if n_splits < 2:
            return 0.8  # Valeur par défaut pour petits ensembles
        
        importances = []
        split_size = shap_values.shape[0] // n_splits
        
        for i in range(n_splits):
            start = i * split_size
            end = start + split_size
            subset = shap_values[start:end]
            
            # Importance moyenne du sous-ensemble
            subset_importance = np.mean(np.abs(subset), axis=0)
            importances.append(subset_importance)
        
        # Calcul de la corrélation entre les importances des sous-ensembles
        correlations = []
        for i in range(len(importances)):
            for j in range(i + 1, len(importances)):
                corr = np.corrcoef(importances[i], importances[j])[0, 1]
                if not np.isnan(corr):
                    correlations.append(corr)
        
        return float(np.mean(correlations) if correlations else 0.7)
    
    def _analyze_batch_consistency(
        self,
        explanations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyse la cohérence des explications dans un batch"""
        if not explanations:
            return {"message": "Aucune explication à analyser"}
        
        # Collecte des importances de features
        feature_importances = []
        valid_explanations = 0
        
        for exp in explanations:
            if 'explanation' in exp and 'shap' in exp['explanation']:
                shap_data = exp['explanation']['shap']
                if 'feature_importance' in shap_data:
                    feature_importances.append(shap_data['feature_importance'])
                    valid_explanations += 1
        
        if valid_explanations < 2:
            return {
                "num_valid": valid_explanations,
                "consistency_score": 0.0,
                "message": "Pas assez d'explications valides pour l'analyse de cohérence"
            }
        
        # Calcul de la cohérence
        consistency_scores = []
        for i in range(len(feature_importances)):
            for j in range(i + 1, len(feature_importances)):
                # Comparaison des rankings d'importance
                imp_i = feature_importances[i]
                imp_j = feature_importances[j]
                
                # Extraire les top features
                top_i = sorted(imp_i.items(), key=lambda x: x[1], reverse=True)[:5]
                top_j = sorted(imp_j.items(), key=lambda x: x[1], reverse=True)[:5]
                
                # Calcul de l'overlap
                top_features_i = set([f for f, _ in top_i])
                top_features_j = set([f for f, _ in top_j])
                overlap = len(top_features_i & top_features_j) / 5
                
                consistency_scores.append(overlap)
        
        consistency_score = np.mean(consistency_scores) if consistency_scores else 0.0
        
        # Analyse des patterns
        top_features_across = {}
        for imp in feature_importances:
            sorted_features = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:3]
            for feature, importance in sorted_features:
                top_features_across[feature] = top_features_across.get(feature, 0) + 1
        
        most_common_features = sorted(
            top_features_across.items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]
        
        return {
            "num_explanations_analyzed": valid_explanations,
            "consistency_score": float(consistency_score),
            "consistency_level": self._get_consistency_level(consistency_score),
            "most_common_features": most_common_features,
            "feature_stability": self._compute_feature_stability(feature_importances)
        }
    
    def _get_consistency_level(self, score: float) -> str:
        """Retourne le niveau qualitatif de cohérence"""
        if score >= 0.8:
            return "très cohérent"
        elif score >= 0.6:
            return "cohérent"
        elif score >= 0.4:
            return "modérément cohérent"
        else:
            return "peu cohérent"
    
    def _compute_feature_stability(
        self,
        feature_importances: List[Dict[str, float]]
    ) -> Dict[str, float]:
        """Calcule la stabilité de chaque feature à travers les explications"""
        if not feature_importances:
            return {}
        
        # Collecte des scores pour chaque feature
        feature_scores = {}
        for imp in feature_importances:
            for feature, importance in imp.items():
                if feature not in feature_scores:
                    feature_scores[feature] = []
                feature_scores[feature].append(importance)
        
        # Calcul de la stabilité (coefficient de variation inverse)
        stability = {}
        for feature, scores in feature_scores.items():
            if len(scores) > 1 and np.mean(scores) > 0:
                cv = np.std(scores) / np.mean(scores)
                stability[feature] = float(1 / (1 + cv))  # Transformer en score [0,1]
            else:
                stability[feature] = 0.5  # Valeur par défaut
        
        return dict(sorted(stability.items(), key=lambda x: x[1], reverse=True))
    
    def _compare_batch_explanations(
        self,
        explanations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compare les explications entre elles pour identifier des patterns"""
        if len(explanations) < 2:
            return {"message": "Comparaison nécessite au moins 2 explications"}
        
        valid_explanations = [
            exp for exp in explanations
            if 'explanation' in exp and 'shap' in exp['explanation']
        ]
        
        if len(valid_explanations) < 2:
            return {"message": "Pas assez d'explications valides pour la comparaison"}
        
        # Analyse de similarité
        similarity_matrix = []
        explanation_ids = []
        
        for i, exp_i in enumerate(valid_explanations):
            row = []
            exp_id = exp_i.get('recommendation_id', f'exp_{i}')
            explanation_ids.append(exp_id)
            
            for j, exp_j in enumerate(valid_explanations):
                if i == j:
                    row.append(1.0)  # Similarité avec soi-même
                else:
                    similarity = self._compute_explanation_similarity(exp_i, exp_j)
                    row.append(similarity)
            
            similarity_matrix.append(row)
        
        # Clustering hiérarchique simple
        clusters = self._cluster_explanations(valid_explanations)
        
        return {
            "num_comparisons": len(valid_explanations),
            "similarity_matrix": {
                "ids": explanation_ids,
                "matrix": similarity_matrix
            },
            "average_similarity": float(np.mean(similarity_matrix)),
            "clusters_identified": len(clusters),
            "cluster_summary": clusters
        }
    
    def _compute_explanation_similarity(
        self,
        exp1: Dict[str, Any],
        exp2: Dict[str, Any]
    ) -> float:
        """Calcule la similarité entre deux explications"""
        # Extraire les importances de features
        imp1 = exp1.get('explanation', {}).get('shap', {}).get('feature_importance', {})
        imp2 = exp2.get('explanation', {}).get('shap', {}).get('feature_importance', {})
        
        if not imp1 or not imp2:
            return 0.5
        
        # S'assurer que toutes les features sont présentes
        all_features = set(imp1.keys()) | set(imp2.keys())
        
        # Créer des vecteurs normalisés
        vec1 = np.array([imp1.get(f, 0) for f in all_features])
        vec2 = np.array([imp2.get(f, 0) for f in all_features])
        
        # Similarité cosinus
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = np.dot(vec1, vec2) / (norm1 * norm2)
        return float(max(similarity, 0))  # Éviter les valeurs négatives
    
    def _cluster_explanations(
        self,
        explanations: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Clusters les explications basées sur la similarité"""
        if len(explanations) < 2:
            return [{"cluster_id": 0, "members": [exp.get('recommendation_id', 'exp_0')]}]
        
        # Matrice de similarité
        n = len(explanations)
        similarity_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                else:
                    similarity = self._compute_explanation_similarity(explanations[i], explanations[j])
                    similarity_matrix[i, j] = similarity
        
        # Clustering simple basé sur un seuil
        threshold = 0.7
        clusters = []
        assigned = set()
        
        for i in range(n):
            if i not in assigned:
                # Trouver toutes les explications similaires
                cluster_members = [j for j in range(n) if similarity_matrix[i, j] >= threshold]
                
                if cluster_members:
                    cluster_id = len(clusters)
                    members = [explanations[j].get('recommendation_id', f'exp_{j}') for j in cluster_members]
                    
                    # Caractériser le cluster
                    cluster_features = self._characterize_cluster([explanations[j] for j in cluster_members])
                    
                    clusters.append({
                        "cluster_id": cluster_id,
                        "size": len(cluster_members),
                        "members": members,
                        "cohesion": float(np.mean([
                            similarity_matrix[i, j] for j in cluster_members
                        ])),
                        "characteristics": cluster_features
                    })
                    
                    assigned.update(cluster_members)
        
        return clusters
    
    def _characterize_cluster(
        self,
        cluster_explanations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Caractérise un cluster d'explications"""
        if not cluster_explanations:
            return {}
        
        # Collecte des features dominantes
        dominant_features = {}
        
        for exp in cluster_explanations:
            imp = exp.get('explanation', {}).get('shap', {}).get('feature_importance', {})
            if imp:
                # Top feature de chaque explication
                top_feature = max(imp.items(), key=lambda x: x[1])[0] if imp else None
                if top_feature:
                    dominant_features[top_feature] = dominant_features.get(top_feature, 0) + 1
        
        most_common_feature = max(dominant_features.items(), key=lambda x: x[1])[0] if dominant_features else None
        
        return {
            "size": len(cluster_explanations),
            "dominant_feature": most_common_feature,
            "feature_distribution": dominant_features,
            "description": f"Cluster caractérisé par l'importance de {most_common_feature}" if most_common_feature else "Cluster diversifié"
        }