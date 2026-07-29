import numpy as np
import pathos.helpers as ph
from pathos.multiprocessing import ProcessingPool
from scipy.spatial.distance import jaccard, euclidean, cosine
from method.simulation import Simulation, DiverseSimulation
from sklearn.neighbors import KernelDensity
import os
import gc
class Learner:
    def __init__(self, dim: int, samples: int=500, threshold: float=0.24, kde: bool=False, diverse: bool=False, verbose: bool=False, parallel: bool=True, diversity: float=0.35) -> None:
        
        self.best_params = None
        self.diverse = diverse
        self.DEBUG = verbose
        self.cap_dim = dim
        self.parallel = parallel
        self.kde = kde
        self.diversity = diversity
        
        # algo hyperparameters
        self.sample_bank = samples
        self.threshold = threshold
        self.cores = ph.cpu_count()
        self.learner_updates = 0

        # ABC parameters
        self.observations = []
        self.possible_constraints = [] # all accepted constraint combinations
        self.min = None
        self.max = None
        self.truncate = 100
        self.kdes = []

    def learn(self, env: object, observation: list) -> None:
        
        samples = self._sample()
        
        observations = [observation for i in range(self.sample_bank)]
        envs = [env for i in range(self.sample_bank)]

        if self.parallel:
            p = ProcessingPool(self.cores)
            if self.diverse:
                results = list(p.map(self._diverse_rejection_sampling, samples, envs, observations))
            else:
                results = list(p.map(self._rejection_sampling, samples, envs, observations))
        else:
            if self.diverse:
                results = [self._diverse_rejection_sampling(sample, env, observation) for sample, env, observation in zip(samples, envs, observations)]
            else:
                results = [self._rejection_sampling(sample, env, observation) for sample, env, observation in zip(samples, envs, observations)]

        results = [r for r in results if type(r[0]) != type(None)]
        sorted_results = [sort[0] for sort in sorted(results, key=lambda x: x[1])]

        if len(sorted_results) > 0:
            print("Found " + str(len(sorted_results)) + " samples")
            if len(sorted_results) > self.truncate:
                sorted_results = sorted_results[:self.truncate]
            self.possible_constraints.extend(sorted_results)
            self.learner_updates += 1
            if self.kde:
                kde = KernelDensity(kernel='gaussian', bandwidth="silverman", metric="matching").fit(np.array(sorted_results))
                self.kdes.append(kde)
        else:
            print("No samples found")

        if len(self.possible_constraints) > 0:
            if self.kde:
                # if we have KDEs, we calculate the maximum likelihood constraints
                self.best_params = self._do_kde_calculations()
            else:
                self.best_params = self._calculate_params()
        else:
            self.best_params = None
    
    def _rejection_sampling(self, sample, env, observation):
        sim = Simulation(env, capabilities=sample)
        trace = sim.simulate()
        if trace is None:
            del sim
            return (None, 1.0)

        print("Length of trace: ", len(trace), "Length of observation: ", len(observation)) if self.DEBUG else None
        
        # turn list of states into a flat numpy array
        trace_vector = np.array(trace).flatten()
        observation_vector = np.array(observation).flatten()

        loss = self._cosine_loss(trace_vector, observation_vector)

        if loss < self.threshold:
            del sim
            gc.collect()
            print("Accepted: ", sample, " with loss: ", loss) if self.DEBUG else None
            return (sample, loss)
        else:
            del sim
            gc.collect()
            print("Rejected: ", sample, " with loss: ", loss) if self.DEBUG else None
            return (None, loss)
        
    def _diverse_rejection_sampling(self, sample, env, observation):
        sim = DiverseSimulation(env, capabilities=sample)
        traces = sim.simulate(self.diversity)
        if not traces:
            del sim
            return (None, 1.0)

        print("Number of traces: ", len(traces), "Length of observation: ", len(observation)) if self.DEBUG else None
        
        # turn list of states into a flat numpy array
        traces_vectors = [np.array(trace).flatten() for trace in traces]
        observation_vector = np.array(observation).flatten()

        losses = np.array([self._cosine_loss(trace_vector, observation_vector[:trace_vector.shape[0]]) for trace_vector in traces_vectors])

        if (losses < self.threshold).any():
            del sim
            gc.collect()
            print("Accepted: ", sample, " with loss: ", min(losses)) if self.DEBUG else None
            return (sample, min(losses))
        else:
            del sim
            gc.collect()
            print("Rejected: ", sample, " with loss: ", min(losses)) if self.DEBUG else None
            return (None, min(losses))

    def _calculate_params(self) -> list:
        "Do simple counts among the possible constraints"
        counts = np.sum(self.possible_constraints, axis=0)/len(self.possible_constraints)
        print("Counts: ", counts) if self.DEBUG else None
        # binarize the coounts
        binarized_counts = [1 if count > 0.5 else 0 for count in counts]
        return binarized_counts
    
    def _sample(self) -> list:
        # sample capability space with positive bias (P(1) = 0.7)
        binary_vecs = np.random.choice([0, 1], size=(self.sample_bank, self.cap_dim), p=[0.3, 0.7])
        return binary_vecs.tolist()
    
    def _jaccard_loss(self, trace: np.array, observation: np.array) -> float:
        # If the vectors are of different lengths, they are equalized to length of the true observation vector.
        if len(trace) > len(observation):
            trace = trace[:observation.shape[0]]
        elif len(trace) < len(observation):
            trace = np.pad(trace, (0, len(observation) - len(trace)), 'constant')

        return jaccard(trace, observation)
    
    def _euclidean_loss(self, trace: np.array, observation: np.array) -> float:
        # If the vectors are of different lengths, they are equalized to length of the true observation vector.
        if len(trace) > len(observation):
            trace = trace[:observation.shape[0]]
        elif len(trace) < len(observation):
            trace = np.pad(trace, (0, len(observation) - len(trace)), 'constant')

        return euclidean(trace, observation)
    
    def _cosine_loss(self, trace: np.array, observation: np.array) -> float:
        # If the vectors are of different lengths, they are equalized to length of the true observation vector.
        if len(trace) > len(observation):
            trace = trace[:observation.shape[0]]
        elif len(trace) < len(observation):
            trace = np.pad(trace, (0, len(observation) - len(trace)), 'constant')

        return cosine(trace, observation)
    
    def _do_kde_calculations(self):
        """Returns the maximum likelihood constraints from the possible constraints so far by running through the list of all accepted constraint combinations and finding the one with the maximum sum of log likelihoods
        :return: The maximum likelihood constraints"""
        #find max likelihood constraints
        kde_scores = np.zeros(len(self.possible_constraints))
        for i in range(len(self.kdes)):
            kde = self.kdes[i]
            score = kde.score_samples(np.array(self.possible_constraints))
            kde_scores = kde_scores + np.array(score)

        max_likelihood_index = np.argmax(kde_scores)
        mlc = self.possible_constraints[max_likelihood_index]
        return mlc

class CachedLearner(Learner):
    def __init__(self, capabilities: list, samples: int=500, threshold: float=0.24, kde: bool=False, diverse: bool=False, diversity: float=0.35, verbose: bool=False, parallel: bool=True) -> None:
        super().__init__(dim=len(capabilities), samples=samples, threshold=threshold, kde=kde, diverse=diverse, verbose=verbose, parallel=parallel, diversity=diversity)
        self.diversity = diversity

    def learn(self, env: str=None, observation: list=None) -> None:
        assert env is not None, "Environment must be specified for PrecomputedLearner."
        assert observation is not None, "Observation must be specified for PrecomputedLearner."
        
        buffer = self._load_env(env)
        accepted_samples = []

        if self.diverse:
            for sample in buffer.keys():
                trajectories = buffer[sample]
                if len(trajectories) == 0:
                    continue
                for trajectory in trajectories:
                    trace_vector = np.array(trajectory).flatten()
                    observation_vector = np.array(observation).flatten()
                    loss = self._cosine_loss(trace_vector, observation_vector[:trace_vector.shape[0]])
                    if loss < self.threshold:
                        print("Accepted: ", sample, " with loss: ", loss) if self.DEBUG else None
                        accepted_samples.append((sample, loss))
                        break # only accept a sample once
                    else:
                        print("Rejected: ", sample, " with loss: ", loss) if self.DEBUG else None

        else:
            for sample in buffer.keys():
                trajectory = buffer[sample]
                if len(trajectory) == 0:
                    continue
                trace_vector = np.array(trajectory).flatten()
                observation_vector = np.array(observation).flatten()
                loss = self._cosine_loss(trace_vector, observation_vector)
                if loss < self.threshold:
                    print("Accepted: ", sample, " with loss: ", loss) if self.DEBUG else None
                    accepted_samples.append((sample, loss))
                else:
                    print("Rejected: ", sample, " with loss: ", loss) if self.DEBUG else None
            
        # sort the accepted samples by loss
        accepted_samples = sorted(accepted_samples, key=lambda x: x[1])
        accepted_samples = [sample[0] for sample in accepted_samples]

        if len(accepted_samples) > 0:
            print("Found " + str(len(accepted_samples)) + " samples") if self.DEBUG else None
            if len(accepted_samples) > self.truncate:
                accepted_samples = accepted_samples[:self.truncate]
            self.possible_constraints.extend(accepted_samples)
            self.learner_updates += 1
            if self.kde:
                kde = KernelDensity(kernel='gaussian', bandwidth="silverman", metric="hamming").fit(np.array(accepted_samples))
                self.kdes.append(kde)
        else:
            print("No samples found") if self.DEBUG else None

        if len(self.possible_constraints) > 0:
            if self.kde:
                # if we have KDEs, we calculate the maximum likelihood constraints
                self.best_params = self._do_kde_calculations()
            else:
                self.best_params = self._calculate_params()
        else:
            self.best_params = None
        
    def _load_env(self, env: str) -> dict:
        # get the environment from the file with the naming convention "{env}.npy"
        if self.diverse:
            env_path = os.path.join(os.getcwd(), f"precompute/diverse_rollouts/{env}_{self.diversity}.npy")
        else:
            env_path = os.path.join(os.getcwd(), f"precompute/rollouts/{env}.npy")
        if not os.path.exists(env_path) and self.diverse:
            raise FileNotFoundError(
                f"Diverse rollout cache not found: {env_path}. "
                "Run get_diverse_rollouts.sh or precompute/precompute_rollouts.py "
                "with --diverse before using CachedLearner(diverse=True)."
            )
        elif not os.path.exists(env_path):
            raise FileNotFoundError(
                f"Rollout cache not found: {env_path}. "
                "Run get_rollouts.sh or precompute/precompute_rollouts.py before using CachedLearner."
            )
        
        return np.load(env_path, allow_pickle=True).item()
