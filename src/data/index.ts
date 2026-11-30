import type { GpuSpec, ModelSpec } from '../calc/types';
import gpusJson from './gpus.json';
import modelsJson from './models.json';

export const GPUS = gpusJson as GpuSpec[];
export const MODELS = modelsJson as ModelSpec[];
