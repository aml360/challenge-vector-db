use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use ndarray::{Array1, Array2, Array3};
use ndarray_npy::{read_npy, write_npy};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyType};
use pyo3::Bound;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};

#[derive(Clone, Copy, Debug)]
enum Metric {
    L2,
    Cosine,
}

impl Metric {
    fn from_str(value: &str) -> PyResult<Self> {
        match value {
            "l2" => Ok(Self::L2),
            "cosine" => Ok(Self::Cosine),
            other => Err(PyValueError::new_err(format!(
                "Unsupported metric '{other}'"
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::L2 => "l2",
            Self::Cosine => "cosine",
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    #[serde(rename = "type")]
    index_type: String,
    dim: usize,
    metric: String,
    params: JsonValue,
    version: u32,
}

impl Manifest {
    fn path(folder: &Path) -> PathBuf {
        folder.join("manifest.json")
    }

    fn write(folder: &Path, manifest: &Manifest) -> PyResult<()> {
        let tmp_path = folder.join("manifest.json.tmp");
        let final_path = Self::path(folder);
        let data = serde_json::to_vec_pretty(manifest)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        {
            let mut file =
                File::create(&tmp_path).map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
            file.write_all(&data)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
            file.flush()
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        }
        fs::rename(&tmp_path, &final_path).map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }

    fn read(folder: &Path) -> PyResult<Self> {
        let path = Self::path(folder);
        let data = fs::read(path).map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        serde_json::from_slice(&data).map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }
}

fn ensure_folder(path: &Path) -> PyResult<()> {
    fs::create_dir_all(path).map_err(|err| PyRuntimeError::new_err(err.to_string()))
}

fn convert_ids(ids: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    Python::attach(|_py| {
        if let Ok(array) = ids.clone().cast::<PyArray1<u64>>() {
            let readonly: PyReadonlyArray1<'_, u64> = array.readonly();
            return readonly
                .as_slice()
                .map(|slice| slice.to_vec())
                .map_err(|err| PyValueError::new_err(err.to_string()));
        }
        if let Ok(array) = ids.clone().cast::<PyArray1<i64>>() {
            let readonly: PyReadonlyArray1<'_, i64> = array.readonly();
            let slice = readonly
                .as_slice()
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            let mut result = Vec::with_capacity(slice.len());
            for &value in slice {
                if value < 0 {
                    return Err(PyValueError::new_err("id must be non-negative"));
                }
                result.push(value as u64);
            }
            return Ok(result);
        }
        let values: Vec<u64> = ids.extract()?;
        Ok(values)
    })
}

fn convert_matrix(obj: &Bound<'_, PyAny>, dim: usize) -> PyResult<(usize, Vec<f32>)> {
    Python::attach(|_py| {
        if let Ok(array) = obj.clone().cast::<PyArray2<f32>>() {
            let readonly: PyReadonlyArray2<'_, f32> = array.readonly();
            let shape = readonly.shape();
            if shape.len() != 2 {
                return Err(PyValueError::new_err("vectors must be a 2D array"));
            }
            if shape[1] != dim {
                return Err(PyValueError::new_err(format!(
                    "expected vectors with dimension {dim}, got {}",
                    shape[1]
                )));
            }
            let slice = readonly
                .as_slice()
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            return Ok((shape[0], slice.to_vec()));
        }
        let rows: Vec<Vec<f32>> = obj.extract()?;
        let row_count = rows.len();
        let mut data = Vec::with_capacity(row_count * dim);
        for values in rows {
            if values.len() != dim {
                return Err(PyValueError::new_err(format!(
                    "expected vector length {dim}, got {}",
                    values.len()
                )));
            }
            data.extend_from_slice(&values);
        }
        Ok((row_count, data))
    })
}

fn convert_vector(obj: &Bound<'_, PyAny>, dim: usize) -> PyResult<Vec<f32>> {
    Python::attach(|_py| {
        if let Ok(array) = obj.clone().cast::<PyArray1<f32>>() {
            let readonly: PyReadonlyArray1<'_, f32> = array.readonly();
            let slice = readonly
                .as_slice()
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            if slice.len() != dim {
                return Err(PyValueError::new_err(format!(
                    "expected vector of length {dim}, got {}",
                    slice.len()
                )));
            }
            return Ok(slice.to_vec());
        }
        if let Ok(array) = obj.clone().cast::<PyArray2<f32>>() {
            let readonly: PyReadonlyArray2<'_, f32> = array.readonly();
            let shape = readonly.shape();
            if shape.len() == 1 {
                let slice = readonly
                    .as_slice()
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
                if slice.len() != dim {
                    return Err(PyValueError::new_err(format!(
                        "expected vector of length {dim}, got {}",
                        slice.len()
                    )));
                }
                return Ok(slice.to_vec());
            }
        }
        let values: Vec<f32> = obj.extract()?;
        if values.len() != dim {
            return Err(PyValueError::new_err(format!(
                "expected vector of length {dim}, got {}",
                values.len()
            )));
        }
        Ok(values)
    })
}

fn metric_distance(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        Metric::L2 => l2_distance(a, b),
        Metric::Cosine => cosine_distance(a, b),
    }
}

fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        let diff = x - y;
        sum += diff * diff;
    }
    sum.sqrt()
}

fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a = a.iter().map(|v| v * v).sum::<f32>().sqrt();
    let norm_b = b.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 1.0;
    }
    let similarity = dot / (norm_a * norm_b);
    1.0 - similarity
}

struct ScoredId {
    distance: f32,
    id: u64,
}

impl Ord for ScoredId {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .partial_cmp(&self.distance)
            .unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for ScoredId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for ScoredId {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance && self.id == other.id
    }
}

impl Eq for ScoredId {}

fn top_k(
    metric: Metric,
    vectors: &[f32],
    ids: &[u64],
    query: &[f32],
    dim: usize,
    k: usize,
) -> Vec<(u64, f32)> {
    let mut heap: BinaryHeap<ScoredId> = BinaryHeap::with_capacity(k);
    for (idx, chunk) in vectors.chunks(dim).enumerate() {
        let distance = metric_distance(metric, chunk, query);
        let scored = ScoredId {
            distance,
            id: ids[idx],
        };
        if heap.len() < k {
            heap.push(scored);
        } else if let Some(mut top) = heap.peek_mut() {
            if scored.distance < top.distance {
                *top = scored;
            }
        }
    }
    let mut results: Vec<ScoredId> = heap.into_iter().collect();
    results.sort_by(|a, b| {
        a.distance
            .partial_cmp(&b.distance)
            .unwrap_or(Ordering::Equal)
    });
    results
        .into_iter()
        .map(|entry| (entry.id, entry.distance))
        .collect()
}

fn nearest_centroid(point: &[f32], centroids: &[f32], dim: usize) -> usize {
    let mut best_idx = 0_usize;
    let mut best_distance = f32::MAX;
    for (idx, centroid) in centroids.chunks(dim).enumerate() {
        let distance = l2_distance(point, centroid);
        if distance < best_distance {
            best_distance = distance;
            best_idx = idx;
        }
    }
    best_idx
}

// Used https://github.com/scikit-learn/scikit-learn/blob/c60dae2060/sklearn/cluster/_kmeans.py#L1186 as reference
fn kmeans(points: &[f32], dim: usize, clusters: usize, max_iters: usize) -> Vec<f32> {
    let point_count = points.len() / dim;
    if point_count == 0 || clusters == 0 {
        return Vec::new();
    }
    let target_clusters = clusters.min(point_count);
    let mut rng = StdRng::seed_from_u64(42);
    let mut indices: Vec<usize> = (0..point_count).collect();
    indices.shuffle(&mut rng);
    let mut centroids = Vec::with_capacity(target_clusters * dim);
    for &idx in indices.iter().take(target_clusters) {
        centroids.extend_from_slice(&points[idx * dim..(idx + 1) * dim]);
    }
    if centroids.len() < target_clusters * dim {
        let last = centroids[(centroids.len() - dim)..].to_vec();
        while centroids.len() < target_clusters * dim {
            centroids.extend_from_slice(&last);
        }
    }

    let mut assignments = vec![0_usize; point_count];
    let mut counts = vec![0_usize; target_clusters];
    let mut sums = vec![0_f32; target_clusters * dim];

    for _ in 0..max_iters.max(1) {
        let mut changed = false;
        counts.fill(0);
        sums.fill(0.0);
        for (point_idx, point) in points.chunks(dim).enumerate() {
            let centroid_idx = nearest_centroid(point, &centroids, dim);
            if assignments[point_idx] != centroid_idx {
                changed = true;
                assignments[point_idx] = centroid_idx;
            }
            counts[centroid_idx] += 1;
            let sum_slice = &mut sums[centroid_idx * dim..(centroid_idx + 1) * dim];
            for (sum, value) in sum_slice.iter_mut().zip(point) {
                *sum += *value;
            }
        }
        for centroid_idx in 0..target_clusters {
            let centroid_slice = &mut centroids[centroid_idx * dim..(centroid_idx + 1) * dim];
            if counts[centroid_idx] == 0 {
                continue;
            }
            let inv = 1.0 / counts[centroid_idx] as f32;
            for (value, sum) in centroid_slice
                .iter_mut()
                .zip(sums[centroid_idx * dim..(centroid_idx + 1) * dim].iter())
            {
                *value = *sum * inv;
            }
        }
        if !changed {
            break;
        }
    }
    centroids
}

fn encode_residual(
    residual: &[f32],
    codebooks: &[f32],
    m: usize,
    ksub: usize,
    sub_dim: usize,
) -> Vec<u8> {
    let mut codes = Vec::with_capacity(m);
    for sub_idx in 0..m {
        let start = sub_idx * sub_dim;
        let segment = &residual[start..start + sub_dim];
        let mut best_idx = 0_usize;
        let mut best_distance = f32::MAX;
        let codebook_offset = sub_idx * ksub * sub_dim;
        for code_idx in 0..ksub {
            let centroid = &codebooks
                [codebook_offset + code_idx * sub_dim..codebook_offset + (code_idx + 1) * sub_dim];
            let distance = l2_distance(segment, centroid);
            if distance < best_distance {
                best_distance = distance;
                best_idx = code_idx;
            }
        }
        codes.push(best_idx as u8);
    }
    codes
}

fn decode_code(
    centroid: &[f32],
    codebooks: &[f32],
    codes: &[u8],
    m: usize,
    ksub: usize,
    sub_dim: usize,
    buffer: &mut Vec<f32>,
) {
    buffer.clear();
    buffer.extend_from_slice(centroid);
    for sub_idx in 0..m {
        let code = codes[sub_idx] as usize;
        let codebook_offset = sub_idx * ksub * sub_dim + code * sub_dim;
        for j in 0..sub_dim {
            buffer[sub_idx * sub_dim + j] += codebooks[codebook_offset + j];
        }
    }
}

struct BruteForceIndex {
    dim: usize,
    metric: Metric,
    ids: Vec<u64>,
    vectors: Vec<f32>,
}

impl BruteForceIndex {
    fn new(dim: usize, metric: Metric) -> Self {
        Self {
            dim,
            metric,
            ids: Vec::new(),
            vectors: Vec::new(),
        }
    }

    fn add_batch(&mut self, ids: Vec<u64>, vectors: Vec<f32>, dim: usize) -> PyResult<()> {
        if dim != self.dim {
            return Err(PyValueError::new_err("dimension mismatch"));
        }
        if ids.is_empty() {
            return Ok(());
        }
        if vectors.len() != ids.len() * self.dim {
            return Err(PyValueError::new_err(
                "vectors length must be ids.len() * dim",
            ));
        }
        self.ids.extend(ids);
        self.vectors.extend(vectors);
        Ok(())
    }

    fn search(&self, query: Vec<f32>, k: usize) -> Vec<(u64, f32)> {
        let k = k.min(self.ids.len());
        if k == 0 {
            return Vec::new();
        }
        top_k(self.metric, &self.vectors, &self.ids, &query, self.dim, k)
    }

    fn save(&self, folder: &Path) -> PyResult<()> {
        ensure_folder(folder)?;
        let ids_array = Array1::from(self.ids.clone());
        let vectors_array =
            Array2::from_shape_vec((self.ids.len(), self.dim), self.vectors.clone())
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        write_npy(folder.join("ids.npy"), &ids_array)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        write_npy(folder.join("vectors.npy"), &vectors_array)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let manifest = Manifest {
            index_type: "bruteforce".to_string(),
            dim: self.dim,
            metric: self.metric.as_str().to_string(),
            params: json!({}),
            version: 1,
        };
        Manifest::write(folder, &manifest)
    }

    fn load(folder: &Path) -> PyResult<Self> {
        let manifest = Manifest::read(folder)?;
        if manifest.index_type != "bruteforce" {
            return Err(PyValueError::new_err(format!(
                "manifest type '{}' does not match BruteForceIndex",
                manifest.index_type
            )));
        }
        let ids_array: Array1<u64> = read_npy(folder.join("ids.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let vectors_array: Array2<f32> = read_npy(folder.join("vectors.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        if vectors_array.shape()[1] != manifest.dim {
            return Err(PyValueError::new_err("vector dimension mismatch"));
        }
        Ok(Self {
            dim: manifest.dim,
            metric: Metric::from_str(&manifest.metric)?,
            ids: ids_array.to_vec(),
            vectors: vectors_array.into_raw_vec(),
        })
    }

    fn size(&self) -> usize {
        self.ids.len()
    }
}

struct IvfFlatIndex {
    dim: usize,
    metric: Metric,
    nlist: usize,
    centroids: Vec<f32>,
    lists_ids: Vec<Vec<u64>>,
    lists_vectors: Vec<Vec<f32>>,
    trained: bool,
    total: usize,
}

impl IvfFlatIndex {
    fn new(dim: usize, nlist: usize, metric: Metric) -> Self {
        Self {
            dim,
            metric,
            nlist,
            centroids: Vec::new(),
            lists_ids: Vec::new(),
            lists_vectors: Vec::new(),
            trained: false,
            total: 0,
        }
    }

    fn train(&mut self, samples: Vec<f32>, count: usize, max_iters: usize) -> PyResult<()> {
        if count == 0 {
            return Err(PyValueError::new_err(
                "sample_vectors must contain at least one vector",
            ));
        }
        let clusters = self.nlist.min(count).max(1);
        let centroids = kmeans(&samples, self.dim, clusters, max_iters.max(1));
        if centroids.is_empty() {
            return Err(PyRuntimeError::new_err(
                "kmeans failed to produce centroids",
            ));
        }
        self.nlist = centroids.len() / self.dim;
        self.centroids = centroids;
        self.lists_ids = vec![Vec::new(); self.nlist];
        self.lists_vectors = vec![Vec::new(); self.nlist];
        self.trained = true;
        self.total = 0;
        Ok(())
    }

    fn add_batch(&mut self, ids: Vec<u64>, vectors: Vec<f32>) -> PyResult<()> {
        if !self.trained {
            return Err(PyRuntimeError::new_err(
                "IVFFlatIndex must be trained before adding vectors",
            ));
        }
        if ids.is_empty() {
            return Ok(());
        }
        if vectors.len() != ids.len() * self.dim {
            return Err(PyValueError::new_err(
                "vectors length must be ids.len() * dim",
            ));
        }
        for (idx, chunk) in vectors.chunks(self.dim).enumerate() {
            let centroid_idx = nearest_centroid(chunk, &self.centroids, self.dim);
            self.lists_ids[centroid_idx].push(ids[idx]);
            self.lists_vectors[centroid_idx].extend_from_slice(chunk);
        }
        self.total += ids.len();
        Ok(())
    }

    fn search(&self, query: Vec<f32>, k: usize, nprobe: usize) -> PyResult<Vec<(u64, f32)>> {
        if !self.trained || self.total == 0 || k == 0 {
            return Ok(Vec::new());
        }
        let k = k.min(self.total);
        let probe = nprobe.max(1).min(self.nlist);
        let mut centroid_dists: Vec<(usize, f32)> = self
            .centroids
            .chunks(self.dim)
            .enumerate()
            .map(|(idx, centroid)| (idx, l2_distance(centroid, &query)))
            .collect();
        centroid_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));

        let mut heap: BinaryHeap<ScoredId> = BinaryHeap::with_capacity(k);
        for &(list_idx, _) in centroid_dists.iter().take(probe) {
            let ids = &self.lists_ids[list_idx];
            if ids.is_empty() {
                continue;
            }
            let vectors = &self.lists_vectors[list_idx];
            for (row_idx, vector) in vectors.chunks(self.dim).enumerate() {
                let distance = metric_distance(self.metric, vector, &query);
                let scored = ScoredId {
                    distance,
                    id: ids[row_idx],
                };
                if heap.len() < k {
                    heap.push(scored);
                } else if let Some(mut top) = heap.peek_mut() {
                    if scored.distance < top.distance {
                        *top = scored;
                    }
                }
            }
        }
        let mut results: Vec<ScoredId> = heap.into_iter().collect();
        results.sort_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(Ordering::Equal)
        });
        Ok(results
            .into_iter()
            .map(|entry| (entry.id, entry.distance))
            .collect())
    }

    fn size(&self) -> usize {
        self.total
    }

    fn save(&self, folder: &Path) -> PyResult<()> {
        if !self.trained {
            return Err(PyRuntimeError::new_err(
                "IVFFlatIndex.save called before training",
            ));
        }
        ensure_folder(folder)?;
        let centroids_array =
            Array2::from_shape_vec((self.nlist, self.dim), self.centroids.clone())
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        write_npy(folder.join("centroids.npy"), &centroids_array)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;

        let mut offsets: Vec<i64> = Vec::with_capacity(self.nlist + 1);
        offsets.push(0);
        let mut flat_ids: Vec<u64> = Vec::with_capacity(self.total);
        let mut flat_vectors: Vec<f32> = Vec::with_capacity(self.total * self.dim);
        for list_idx in 0..self.nlist {
            flat_ids.extend_from_slice(&self.lists_ids[list_idx]);
            flat_vectors.extend_from_slice(&self.lists_vectors[list_idx]);
            offsets.push(flat_ids.len() as i64);
        }
        let offsets_array = Array1::from(offsets);
        write_npy(folder.join("lists_offsets.npy"), &offsets_array)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        write_npy(folder.join("ids.npy"), &Array1::from(flat_ids))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let vectors_array = Array2::from_shape_vec((self.total, self.dim), flat_vectors)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        write_npy(folder.join("vectors.npy"), &vectors_array)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;

        let manifest = Manifest {
            index_type: "ivf_flat".to_string(),
            dim: self.dim,
            metric: self.metric.as_str().to_string(),
            params: json!({"nlist": self.nlist}),
            version: 1,
        };
        Manifest::write(folder, &manifest)
    }

    fn load(folder: &Path) -> PyResult<Self> {
        let manifest = Manifest::read(folder)?;
        if manifest.index_type != "ivf_flat" {
            return Err(PyValueError::new_err(format!(
                "manifest type '{}' does not match IVFFlatIndex",
                manifest.index_type
            )));
        }
        let centroids_array: Array2<f32> = read_npy(folder.join("centroids.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let offsets_array: Array1<i64> = read_npy(folder.join("lists_offsets.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let ids_array: Array1<u64> = read_npy(folder.join("ids.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let vectors_array: Array2<f32> = read_npy(folder.join("vectors.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;

        let nlist = centroids_array.shape()[0];
        if centroids_array.shape()[1] != manifest.dim {
            return Err(PyValueError::new_err("centroid dimension mismatch"));
        }
        if offsets_array.len() != nlist + 1 {
            return Err(PyValueError::new_err("lists_offsets length mismatch"));
        }
        if vectors_array.shape()[1] != manifest.dim {
            return Err(PyValueError::new_err("vector dimension mismatch"));
        }
        let total = ids_array.len();
        if vectors_array.shape()[0] != total {
            return Err(PyValueError::new_err("ids and vectors size mismatch"));
        }

        let mut lists_ids: Vec<Vec<u64>> = Vec::with_capacity(nlist);
        let mut lists_vectors: Vec<Vec<f32>> = Vec::with_capacity(nlist);
        let ids_vec = ids_array.to_vec();
        let vectors_vec = vectors_array.into_raw_vec();
        let mut offsets: Vec<usize> = Vec::with_capacity(offsets_array.len());
        let mut last_value = 0_usize;
        for &value in offsets_array.iter() {
            if value < 0 {
                return Err(PyRuntimeError::new_err(
                    "lists_offsets must be non-negative",
                ));
            }
            let current = value as usize;
            if !offsets.is_empty() && current < last_value {
                return Err(PyRuntimeError::new_err(
                    "lists_offsets must be non-decreasing",
                ));
            }
            last_value = current;
            offsets.push(current);
        }
        if *offsets.last().unwrap_or(&0) != total {
            return Err(PyRuntimeError::new_err(
                "last element of lists_offsets must equal number of ids",
            ));
        }
        for list_idx in 0..nlist {
            let start = offsets[list_idx];
            let end = offsets[list_idx + 1];
            if end < start || end > total {
                return Err(PyRuntimeError::new_err(
                    "invalid offsets in lists_offsets.npy",
                ));
            }
            lists_ids.push(ids_vec[start..end].to_vec());
            let mut list_vectors = Vec::with_capacity((end - start) * manifest.dim);
            for row in start..end {
                let slice = &vectors_vec[row * manifest.dim..(row + 1) * manifest.dim];
                list_vectors.extend_from_slice(slice);
            }
            lists_vectors.push(list_vectors);
        }

        Ok(Self {
            dim: manifest.dim,
            metric: Metric::from_str(&manifest.metric)?,
            nlist,
            centroids: centroids_array.into_raw_vec(),
            lists_ids,
            lists_vectors,
            trained: true,
            total,
        })
    }
}

struct IvfPqIndex {
    dim: usize,
    metric: Metric,
    nlist: usize,
    m: usize,
    ksub: usize,
    sub_dim: usize,
    centroids: Vec<f32>,
    codebooks: Vec<f32>,
    lists_ids: Vec<Vec<u64>>,
    lists_codes: Vec<Vec<u8>>,
    trained: bool,
    total: usize,
}

impl IvfPqIndex {
    fn new(dim: usize, nlist: usize, m: usize, ksub: usize, metric: Metric) -> PyResult<Self> {
        if dim == 0 {
            return Err(PyValueError::new_err("dim must be greater than zero"));
        }
        if nlist == 0 {
            return Err(PyValueError::new_err("nlist must be greater than zero"));
        }
        if m == 0 {
            return Err(PyValueError::new_err("m must be greater than zero"));
        }
        if dim % m != 0 {
            return Err(PyValueError::new_err("dim must be divisible by m"));
        }
        if ksub == 0 || ksub > 256 {
            return Err(PyValueError::new_err("ksub must be in 1..=256"));
        }
        let sub_dim = dim / m;
        Ok(Self {
            dim,
            metric,
            nlist,
            m,
            ksub,
            sub_dim,
            centroids: Vec::new(),
            codebooks: Vec::new(),
            lists_ids: Vec::new(),
            lists_codes: Vec::new(),
            trained: false,
            total: 0,
        })
    }

    fn train(
        &mut self,
        samples: Vec<f32>,
        count: usize,
        kmeans_iters: usize,
        pq_iters: usize,
    ) -> PyResult<()> {
        if count == 0 {
            return Err(PyValueError::new_err(
                "sample_vectors must contain at least one vector",
            ));
        }
        let clusters = self.nlist.min(count).max(1);
        let centroids = kmeans(&samples, self.dim, clusters, kmeans_iters.max(1));
        if centroids.is_empty() {
            return Err(PyRuntimeError::new_err(
                "kmeans failed to produce centroids",
            ));
        }
        self.nlist = centroids.len() / self.dim;
        self.centroids = centroids;

        // Prepare residuals for PQ training
        let mut residuals: Vec<f32> = Vec::with_capacity(count * self.dim);
        for vector in samples.chunks(self.dim) {
            let centroid_idx = nearest_centroid(vector, &self.centroids, self.dim);
            let centroid = &self.centroids[centroid_idx * self.dim..(centroid_idx + 1) * self.dim];
            for (value, c) in vector.iter().zip(centroid) {
                residuals.push(*value - *c);
            }
        }

        let mut codebooks: Vec<f32> = Vec::with_capacity(self.m * self.ksub * self.sub_dim);
        for sub_idx in 0..self.m {
            let mut segment_points: Vec<f32> = Vec::with_capacity(count * self.sub_dim);
            for residual in residuals.chunks(self.dim) {
                let start = sub_idx * self.sub_dim;
                segment_points.extend_from_slice(&residual[start..start + self.sub_dim]);
            }
            if segment_points.is_empty() {
                segment_points = vec![0.0; self.sub_dim];
            }
            let mut segment_codebook = kmeans(
                &segment_points,
                self.sub_dim,
                self.ksub.min(count).max(1),
                pq_iters.max(1),
            );
            if segment_codebook.is_empty() {
                segment_codebook = vec![0.0; self.sub_dim];
            }
            let last = segment_codebook[(segment_codebook.len() - self.sub_dim)..].to_vec();
            while segment_codebook.len() < self.ksub * self.sub_dim {
                segment_codebook.extend_from_slice(&last);
            }
            codebooks.extend_from_slice(&segment_codebook);
        }

        self.codebooks = codebooks;
        self.lists_ids = vec![Vec::new(); self.nlist];
        self.lists_codes = vec![Vec::new(); self.nlist];
        self.total = 0;
        self.trained = true;
        Ok(())
    }

    fn add_batch(&mut self, ids: Vec<u64>, vectors: Vec<f32>) -> PyResult<()> {
        if !self.trained {
            return Err(PyRuntimeError::new_err(
                "IVFPQIndex must be trained before adding vectors",
            ));
        }
        if ids.is_empty() {
            return Ok(());
        }
        if vectors.len() != ids.len() * self.dim {
            return Err(PyValueError::new_err(
                "vectors length must be ids.len() * dim",
            ));
        }
        for (idx, chunk) in vectors.chunks(self.dim).enumerate() {
            let centroid_idx = nearest_centroid(chunk, &self.centroids, self.dim);
            let centroid = &self.centroids[centroid_idx * self.dim..(centroid_idx + 1) * self.dim];
            let mut residual = Vec::with_capacity(self.dim);
            for (value, base) in chunk.iter().zip(centroid) {
                residual.push(*value - *base);
            }
            let codes =
                encode_residual(&residual, &self.codebooks, self.m, self.ksub, self.sub_dim);
            self.lists_ids[centroid_idx].push(ids[idx]);
            self.lists_codes[centroid_idx].extend_from_slice(&codes);
        }
        self.total += ids.len();
        Ok(())
    }

    fn search(
        &self,
        query: Vec<f32>,
        k: usize,
        nprobe: usize,
        rerank_top: Option<usize>,
    ) -> PyResult<Vec<(u64, f32)>> {
        if !self.trained || self.total == 0 || k == 0 {
            return Ok(Vec::new());
        }
        let k = k.min(self.total);
        let probe = nprobe.max(1).min(self.nlist);
        let mut centroid_dists: Vec<(usize, f32)> = self
            .centroids
            .chunks(self.dim)
            .enumerate()
            .map(|(idx, centroid)| (idx, l2_distance(centroid, &query)))
            .collect();
        centroid_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));

        let mut heap: BinaryHeap<ScoredId> = BinaryHeap::with_capacity(k);
        let mut buffer: Vec<f32> = Vec::with_capacity(self.dim);
        for &(list_idx, _) in centroid_dists.iter().take(probe) {
            let ids = &self.lists_ids[list_idx];
            if ids.is_empty() {
                continue;
            }
            let codes = &self.lists_codes[list_idx];
            let centroid = &self.centroids[list_idx * self.dim..(list_idx + 1) * self.dim];
            for row_idx in 0..ids.len() {
                let code_slice = &codes[row_idx * self.m..(row_idx + 1) * self.m];
                decode_code(
                    centroid,
                    &self.codebooks,
                    code_slice,
                    self.m,
                    self.ksub,
                    self.sub_dim,
                    &mut buffer,
                );
                let distance = metric_distance(self.metric, &buffer, &query);
                let scored = ScoredId {
                    distance,
                    id: ids[row_idx],
                };
                if heap.len() < k {
                    heap.push(scored);
                } else if let Some(mut top) = heap.peek_mut() {
                    if scored.distance < top.distance {
                        *top = scored;
                    }
                }
            }
        }
        let mut results: Vec<ScoredId> = heap.into_iter().collect();
        results.sort_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(Ordering::Equal)
        });

        if let Some(rerank) = rerank_top {
            let limit = rerank.min(results.len());
            for entry in &mut results[..limit] {
                entry.distance = entry.distance; // placeholders for future true rerank
            }
        }

        Ok(results
            .into_iter()
            .map(|entry| (entry.id, entry.distance))
            .collect())
    }

    fn size(&self) -> usize {
        self.total
    }

    fn save(&self, folder: &Path) -> PyResult<()> {
        if !self.trained {
            return Err(PyRuntimeError::new_err(
                "IVFPQIndex.save called before training",
            ));
        }
        ensure_folder(folder)?;
        let centroids_array =
            Array2::from_shape_vec((self.nlist, self.dim), self.centroids.clone())
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        write_npy(folder.join("centroids.npy"), &centroids_array)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;

        let mut offsets: Vec<i64> = Vec::with_capacity(self.nlist + 1);
        offsets.push(0);
        let mut flat_ids: Vec<u64> = Vec::with_capacity(self.total);
        let mut flat_codes: Vec<u8> = Vec::with_capacity(self.total * self.m);
        for list_idx in 0..self.nlist {
            flat_ids.extend_from_slice(&self.lists_ids[list_idx]);
            flat_codes.extend_from_slice(&self.lists_codes[list_idx]);
            offsets.push(flat_ids.len() as i64);
        }
        let offsets_array = Array1::from(offsets);
        write_npy(folder.join("lists_offsets.npy"), &offsets_array)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        write_npy(folder.join("ids.npy"), &Array1::from(flat_ids))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let codes_array = Array2::<u8>::from_shape_vec((self.total, self.m), flat_codes)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        write_npy(folder.join("pq_codes.npy"), &codes_array)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let codebooks_array =
            Array3::from_shape_vec((self.m, self.ksub, self.sub_dim), self.codebooks.clone())
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        write_npy(folder.join("pq_codebooks.npy"), &codebooks_array)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;

        let manifest = Manifest {
            index_type: "ivf_pq".to_string(),
            dim: self.dim,
            metric: self.metric.as_str().to_string(),
            params: json!({
                "nlist": self.nlist,
                "m": self.m,
                "ksub": self.ksub,
            }),
            version: 1,
        };
        Manifest::write(folder, &manifest)
    }

    fn load(folder: &Path) -> PyResult<Self> {
        let manifest = Manifest::read(folder)?;
        if manifest.index_type != "ivf_pq" {
            return Err(PyValueError::new_err(format!(
                "manifest type '{}' does not match IVFPQIndex",
                manifest.index_type
            )));
        }
        let centroids_array: Array2<f32> = read_npy(folder.join("centroids.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let offsets_array: Array1<i64> = read_npy(folder.join("lists_offsets.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let ids_array: Array1<u64> = read_npy(folder.join("ids.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let codes_array: Array2<u8> = read_npy(folder.join("pq_codes.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let codebooks_array: Array3<f32> = read_npy(folder.join("pq_codebooks.npy"))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;

        let nlist = centroids_array.shape()[0];
        let dim = centroids_array.shape()[1];
        if dim != manifest.dim {
            return Err(PyValueError::new_err("centroid dimension mismatch"));
        }
        if offsets_array.len() != nlist + 1 {
            return Err(PyValueError::new_err("lists_offsets length mismatch"));
        }
        let total = ids_array.len();
        if codes_array.shape()[0] != total {
            return Err(PyValueError::new_err("ids and pq_codes size mismatch"));
        }
        let m = codebooks_array.shape()[0];
        let ksub = codebooks_array.shape()[1];
        let sub_dim = codebooks_array.shape()[2];
        if dim % m != 0 || sub_dim != dim / m {
            return Err(PyRuntimeError::new_err("invalid pq_codebooks shape"));
        }
        if codes_array.shape()[1] != m {
            return Err(PyRuntimeError::new_err("pq_codes shape mismatch"));
        }

        let mut offsets: Vec<usize> = Vec::with_capacity(offsets_array.len());
        let mut last_value = 0_usize;
        for &value in offsets_array.iter() {
            if value < 0 {
                return Err(PyRuntimeError::new_err(
                    "lists_offsets must be non-negative",
                ));
            }
            let current = value as usize;
            if !offsets.is_empty() && current < last_value {
                return Err(PyRuntimeError::new_err(
                    "lists_offsets must be non-decreasing",
                ));
            }
            last_value = current;
            offsets.push(current);
        }
        if *offsets.last().unwrap_or(&0) != total {
            return Err(PyRuntimeError::new_err(
                "last element of lists_offsets must equal number of ids",
            ));
        }

        let ids_vec = ids_array.to_vec();
        let codes_vec = codes_array.into_raw_vec();
        let mut lists_ids: Vec<Vec<u64>> = Vec::with_capacity(nlist);
        let mut lists_codes: Vec<Vec<u8>> = Vec::with_capacity(nlist);
        for list_idx in 0..nlist {
            let start = offsets[list_idx];
            let end = offsets[list_idx + 1];
            if end < start || end > total {
                return Err(PyRuntimeError::new_err(
                    "invalid offsets in lists_offsets.npy",
                ));
            }
            lists_ids.push(ids_vec[start..end].to_vec());
            let mut list_codes = Vec::with_capacity((end - start) * m);
            for row in start..end {
                list_codes.extend_from_slice(&codes_vec[row * m..(row + 1) * m]);
            }
            lists_codes.push(list_codes);
        }

        Ok(Self {
            dim,
            metric: Metric::from_str(&manifest.metric)?,
            nlist,
            m,
            ksub,
            sub_dim,
            centroids: centroids_array.into_raw_vec(),
            codebooks: codebooks_array.into_raw_vec(),
            lists_ids,
            lists_codes,
            trained: true,
            total,
        })
    }
}

#[pyclass(name = "BruteForceIndex")]
struct PyBruteForceIndex {
    inner: BruteForceIndex,
}

#[pymethods]
impl PyBruteForceIndex {
    #[new]
    fn new(dim: usize, metric: &str) -> PyResult<Self> {
        if dim == 0 {
            return Err(PyValueError::new_err("dim must be greater than zero"));
        }
        Ok(Self {
            inner: BruteForceIndex::new(dim, Metric::from_str(metric)?),
        })
    }

    fn add_batch(&mut self, ids: Bound<'_, PyAny>, vectors: Bound<'_, PyAny>) -> PyResult<()> {
        let ids_vec = convert_ids(&ids)?;
        let (rows, data) = convert_matrix(&vectors, self.inner.dim)?;
        if rows != ids_vec.len() {
            return Err(PyValueError::new_err("ids and vectors size mismatch"));
        }
        Python::attach(|_| self.inner.add_batch(ids_vec, data, self.inner.dim))
    }

    fn search(&self, query: Bound<'_, PyAny>, k: Option<usize>) -> PyResult<Vec<(u64, f32)>> {
        let vector = convert_vector(&query, self.inner.dim)?;
        let k = k.unwrap_or(5);
        let result = Python::attach(|_| self.inner.search(vector, k));
        Ok(result)
    }

    fn size(&self) -> PyResult<usize> {
        Ok(self.inner.size())
    }

    fn dimension(&self) -> PyResult<usize> {
        Ok(self.inner.dim)
    }

    fn save(&self, folder: &str) -> PyResult<()> {
        let path = Path::new(folder);
        Python::attach(|_| self.inner.save(path))
    }

    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, folder: &str) -> PyResult<Self> {
        let path = Path::new(folder);
        let index = Python::attach(|_| BruteForceIndex::load(path))?;
        Ok(Self { inner: index })
    }
}

#[pyclass(name = "IVFFlatIndex")]
struct PyIvfFlatIndex {
    inner: IvfFlatIndex,
}

#[pymethods]
impl PyIvfFlatIndex {
    #[new]
    fn new(dim: usize, nlist: usize, metric: &str) -> PyResult<Self> {
        if dim == 0 {
            return Err(PyValueError::new_err("dim must be greater than zero"));
        }
        if nlist == 0 {
            return Err(PyValueError::new_err("nlist must be greater than zero"));
        }
        Ok(Self {
            inner: IvfFlatIndex::new(dim, nlist, Metric::from_str(metric)?),
        })
    }

    fn train(
        &mut self,
        sample_vectors: Bound<'_, PyAny>,
        max_iters: Option<usize>,
    ) -> PyResult<()> {
        let (rows, data) = convert_matrix(&sample_vectors, self.inner.dim)?;
        if rows == 0 {
            return Err(PyValueError::new_err("sample_vectors cannot be empty"));
        }
        let iters = max_iters.unwrap_or(20).max(1);
        Python::attach(|_| self.inner.train(data, rows, iters))
    }

    fn add_batch(&mut self, ids: Bound<'_, PyAny>, vectors: Bound<'_, PyAny>) -> PyResult<()> {
        let ids_vec = convert_ids(&ids)?;
        let (rows, data) = convert_matrix(&vectors, self.inner.dim)?;
        if rows != ids_vec.len() {
            return Err(PyValueError::new_err("ids and vectors size mismatch"));
        }
        Python::attach(|_| self.inner.add_batch(ids_vec, data))
    }

    fn search(
        &self,
        query: Bound<'_, PyAny>,
        k: Option<usize>,
        nprobe: Option<usize>,
    ) -> PyResult<Vec<(u64, f32)>> {
        let vector = convert_vector(&query, self.inner.dim)?;
        let k = k.unwrap_or(5);
        let nprobe = nprobe.unwrap_or(self.inner.nlist.min(8));
        Python::attach(|_| self.inner.search(vector, k, nprobe))
    }

    fn size(&self) -> PyResult<usize> {
        Ok(self.inner.size())
    }

    fn dimension(&self) -> PyResult<usize> {
        Ok(self.inner.dim)
    }

    fn nlist(&self) -> PyResult<usize> {
        Ok(self.inner.nlist)
    }

    fn save(&self, folder: &str) -> PyResult<()> {
        let path = Path::new(folder);
        Python::attach(|_| self.inner.save(path))
    }

    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, folder: &str) -> PyResult<Self> {
        let path = Path::new(folder);
        let index = Python::attach(|_| IvfFlatIndex::load(path))?;
        Ok(Self { inner: index })
    }
}

#[pyclass(name = "IVFPQIndex")]
struct PyIvfPqIndex {
    inner: IvfPqIndex,
}

#[pymethods]
impl PyIvfPqIndex {
    #[new]
    fn new(dim: usize, nlist: usize, m: usize, ksub: usize, metric: &str) -> PyResult<Self> {
        let metric = Metric::from_str(metric)?;
        let inner = IvfPqIndex::new(dim, nlist, m, ksub, metric)?;
        Ok(Self { inner })
    }

    fn train(
        &mut self,
        sample_vectors: Bound<'_, PyAny>,
        kmeans_iters: Option<usize>,
        pq_iters: Option<usize>,
    ) -> PyResult<()> {
        let (rows, data) = convert_matrix(&sample_vectors, self.inner.dim)?;
        if rows == 0 {
            return Err(PyValueError::new_err("sample_vectors cannot be empty"));
        }
        let kmeans_iters = kmeans_iters.unwrap_or(20).max(1);
        let pq_iters = pq_iters.unwrap_or(20).max(1);
        Python::attach(|_| self.inner.train(data, rows, kmeans_iters, pq_iters))
    }

    fn add_batch(&mut self, ids: Bound<'_, PyAny>, vectors: Bound<'_, PyAny>) -> PyResult<()> {
        let ids_vec = convert_ids(&ids)?;
        let (rows, data) = convert_matrix(&vectors, self.inner.dim)?;
        if rows != ids_vec.len() {
            return Err(PyValueError::new_err("ids and vectors size mismatch"));
        }
        Python::attach(|_| self.inner.add_batch(ids_vec, data))
    }

    fn search(
        &self,
        query: Bound<'_, PyAny>,
        k: Option<usize>,
        nprobe: Option<usize>,
        rerank_top: Option<usize>,
    ) -> PyResult<Vec<(u64, f32)>> {
        let vector = convert_vector(&query, self.inner.dim)?;
        let k = k.unwrap_or(5);
        let nprobe = nprobe.unwrap_or(self.inner.nlist.min(16));
        Python::attach(|_| self.inner.search(vector, k, nprobe, rerank_top))
    }

    fn size(&self) -> PyResult<usize> {
        Ok(self.inner.size())
    }

    fn dimension(&self) -> PyResult<usize> {
        Ok(self.inner.dim)
    }

    fn nlist(&self) -> PyResult<usize> {
        Ok(self.inner.nlist)
    }

    fn m(&self) -> PyResult<usize> {
        Ok(self.inner.m)
    }

    fn ksub(&self) -> PyResult<usize> {
        Ok(self.inner.ksub)
    }

    fn save(&self, folder: &str) -> PyResult<()> {
        let path = Path::new(folder);
        Python::attach(|_| self.inner.save(path))
    }

    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, folder: &str) -> PyResult<Self> {
        let path = Path::new(folder);
        let index = Python::attach(|_| IvfPqIndex::load(path))?;
        Ok(Self { inner: index })
    }
}

#[pyfunction]
fn l2_normalize_inplace(vectors: Bound<'_, PyAny>, dim: usize) -> PyResult<()> {
    if dim == 0 {
        return Ok(());
    }
    Python::attach(|_py| {
        if let Ok(array) = vectors.clone().cast::<PyArray2<f32>>() {
            let shape = array.shape();
            if shape[1] != dim {
                return Err(PyValueError::new_err(format!(
                    "expected array with dimension {dim}, got {}",
                    shape[1]
                )));
            }
            let mut array = unsafe { array.as_array_mut() };
            for mut row in array.outer_iter_mut() {
                let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm > 0.0 {
                    row.iter_mut().for_each(|v| *v /= norm);
                }
            }
            return Ok(());
        }
        if let Ok(array) = vectors.clone().cast::<PyArray1<f32>>() {
            let mut array = unsafe { array.as_array_mut() };
            if array.len() != dim {
                return Err(PyValueError::new_err(format!(
                    "expected vector with dimension {dim}, got {}",
                    array.len()
                )));
            }
            let norm = array.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 0.0 {
                array.iter_mut().for_each(|v| *v /= norm);
            }
            return Ok(());
        }
        Err(PyValueError::new_err(
            "l2_normalize_inplace expects a numpy.ndarray",
        ))
    })
}

#[pymodule]
fn rindex(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBruteForceIndex>()?;
    m.add_class::<PyIvfFlatIndex>()?;
    m.add_class::<PyIvfPqIndex>()?;
    m.add_function(wrap_pyfunction!(l2_normalize_inplace, m)?)?;
    Ok(())
}
