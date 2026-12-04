//! This is the main module that contains various analysis methods for single
//! cell applications. It ranges from scoring gene sets in single cell, to
//! differential gene expression, pseudo-bulking cells and various different
//! metacell approaches.

#[cfg(feature = "bonsai")]
pub mod bonsai;
pub mod cellphonedb;
#[cfg(feature = "cnv")]
pub mod cnv;
pub mod dge_lr;
pub mod dge_pathway_scores;
pub mod dialogue;
pub mod fast_clusters;
pub mod fast_ranking;
pub mod hotspot;
pub mod lm_activity;
pub mod meld;
pub mod milo_r;
pub mod module_scoring;
pub mod nebula;
pub mod nichenet;
pub mod nmf_sc;
pub mod pseudobulk_dge;
pub mod regulon_binarise;
pub mod scenic;
#[cfg(feature = "multi-modal")]
pub mod scslide;
pub mod vision;
