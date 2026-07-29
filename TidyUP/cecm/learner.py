import numpy as np
import pathos.helpers as ph
from pathos.multiprocessing import ProcessingPool
from .density import BDE
from scipy.spatial.distance import jaccard


class Learner:
    def __init__(self, env, dim: int, samples: int=500, threshold: float=0.24, kernel_width: float=0.7, verbose: bool=True, parallel: bool=True) -> None:
        
        self.best_params = None
        self.env = env
        self.DEBUG = verbose
        self.cap_dim = dim
        self.parallel = parallel
        
        # algo hyperparameters
        self.sample_bank = samples
        self.threshold = threshold
        self.kernel_width = kernel_width
        self.cores = ph.cpu_count()
        self.learner_updates = 0

        # ABC parameters
        self.observations = []
        self.possible_constraints = [] # all accepted constraint combinations
        self.min = None
        self.max = None
        self.truncate = 100

        # KDE variables
        self.kde_collection = []

    def learn(self, config: str, observation: list) -> None:
        
        samples = self._sample()
        
        starts = [observation[0] for i in range(self.sample_bank)]
        observations = [observation for i in range(self.sample_bank)]
        configs = [config for i in range(self.sample_bank)]
        
        p = ProcessingPool(self.cores)

        if self.parallel:
            results = list(p.map(self._rejection_sampling, configs, samples, starts, observations))
        else: 
            results = [self._rejection_sampling(config, sample, start, observation) for config, sample, start, observation in zip(configs, samples, starts, observations)]

        results = [r for r in results if type(r[0]) != type(None)]
        sorted_results = [sort[0] for sort in sorted(results, key=lambda x: x[1])]

        if len(sorted_results) > 0:
            print("Found " + str(len(sorted_results)) + " samples")
            if len(sorted_results) > self.truncate:
                sorted_results = sorted_results[:self.truncate]
            self.possible_constraints.extend(sorted_results)
            kde = BDE(lambda_=self.kernel_width).fit(np.array(sorted_results))
            self.kde_collection.append(kde)
            self.learner_updates += 1
        else:
            print("No samples found")

        if len(self.kde_collection) > 0:
            print("Calculating best params with {kde} KDEs".format(kde=len(self.kde_collection)))
            self.best_params = self._do_kde_calculations()
        else:
            self.best_params = None
    
    def _rejection_sampling(self, config, sample, start, observation):
        sim = self.env.from_params(**config, start_state=start, robot_beliefs=sample)

        trace = sim.simulate()

        if trace is None:
            del sim
            return (None, 1.0)

        print("Length of trace: ", len(trace), "Length of observation: ", len(observation)) if self.DEBUG else None
        trace_vector = [state.logical for state in trace]
        trace_vector= np.hstack(trace_vector)
        observation_vector = [state.logical for state in observation]
        observation_vector = np.hstack(observation_vector)

        loss = self._jaccard_loss(trace_vector, observation_vector)

        if loss < self.threshold:
            del sim
            print("Accepted: ", sample, " with loss: ", loss) if self.DEBUG else None
            return (sample, loss)
        else:
            del sim
            print("Rejected: ", sample, " with loss: ", loss) if self.DEBUG else None
            return (None, loss)
        
    def _do_kde_calculations(self) -> list:
        """Returns the maximum likelihood constraints from the possible constraints so far by running through the list of all accepted constraint combinations and finding the one with the maximum sum of log likelihoods
        :return: The maximum likelihood constraints"""
        #find max likelihood constraints
        #TODO: REWORK BECAUSE BDE DOES NOT SUPPORT SCORING SAMPLES
        kde_scores = np.zeros(len(self.possible_constraints))
        for i in range(len(self.kde_collection)):
            kde = self.kde_collection[i]
            score = kde.score_samples(np.array(self.possible_constraints))
            kde_scores = kde_scores + np.array(score)

        max_likelihood_index = np.argmax(kde_scores)
        max_likelihood_constraint = self.possible_constraints[max_likelihood_index]
        return max_likelihood_constraint
    
    def _sample(self) -> list:
        # sample capability space
        binary_vecs = np.random.randint(0,2, size=(self.sample_bank, self.cap_dim))
        return binary_vecs.tolist()
    
    def _jaccard_loss(self, trace: np.array, observation: np.array) -> float:
        # pad the shorter vector with zeros to match the length of the longer vector SHOULD ONLY BE USED AS A SAFEGUARD, TRUNCATION HAPPENS IN THE FUNCTION
        if len(trace) > len(observation):
            observation = np.pad(observation, (0, len(trace) - len(observation)), 'constant')
        elif len(trace) < len(observation):
            trace = np.pad(trace, (0, len(observation) - len(trace)), 'constant')

        return jaccard(trace, observation)
    
    def _set_difference_loss(self, trace: np.array, observation: np.array) -> float:
        pass # TODO: Implement set difference loss function that is bounded between 0 and 1
    


class BernoulliLearner:
    def __init__(self, env, dim: int, samples: int=500, threshold: float=0.24, verbose: bool=False, parallel: bool=True) -> None:
        
        self.best_params = None
        self.env = env
        self.DEBUG = verbose
        self.cap_dim = dim
        self.parallel = parallel
        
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

    def learn(self, config: str, observation: list) -> None:
        
        samples = self._sample()
        
        starts = [observation[0] for i in range(self.sample_bank)]
        observations = [observation for i in range(self.sample_bank)]
        configs = [config for i in range(self.sample_bank)]
        
        p = ProcessingPool(self.cores)

        if self.parallel:
            results = list(p.map(self._rejection_sampling, configs, samples, starts, observations))
        else: 
            results = [self._rejection_sampling(config, sample, start, observation) for config, sample, start, observation in zip(configs, samples, starts, observations)]

        results = [r for r in results if type(r[0]) != type(None)]
        sorted_results = [sort[0] for sort in sorted(results, key=lambda x: x[1])]

        if len(sorted_results) > 0:
            print("Found " + str(len(sorted_results)) + " samples")
            if len(sorted_results) > self.truncate:
                sorted_results = sorted_results[:self.truncate]
            self.possible_constraints.extend(sorted_results)
            self.learner_updates += 1
        else:
            print("No samples found")

        if len(self.possible_constraints) > 0:
            self.best_params = self._calculate_params()
        else:
            self.best_params = None
    
    def _rejection_sampling(self, config, sample, start, observation):
        sim = self.env.from_params(**config, start_state=start, robot_beliefs=sample)

        trace = sim.simulate()

        if trace is None:
            del sim
            return (None, 1.0)

        print("Length of trace: ", len(trace), "Length of observation: ", len(observation)) if self.DEBUG else None
        trace_vector = [state.logical for state in trace]
        trace_vector= np.hstack(trace_vector)
        observation_vector = [state.logical for state in observation]
        observation_vector = np.hstack(observation_vector)

        loss = self._jaccard_loss(trace_vector, observation_vector)

        if loss < self.threshold:
            del sim
            print("Accepted: ", sample, " with loss: ", loss) if self.DEBUG else None
            return (sample, loss)
        else:
            del sim
            print("Rejected: ", sample, " with loss: ", loss) if self.DEBUG else None
            return (None, loss)
        
    def _calculate_params(self) -> list:
        "Do simple counts among the possible constraints"
        counts = np.sum(self.possible_constraints, axis=0)/len(self.possible_constraints)
        print("Counts: ", counts)
        # binarize the coounts
        binarized_counts = [1 if count > 0.5 else 0 for count in counts]
        return binarized_counts
    
    def _sample(self) -> list:
        # sample capability space
        binary_vecs = np.random.randint(0,2, size=(self.sample_bank, self.cap_dim))
        return binary_vecs.tolist()
    
    def _jaccard_loss(self, trace: np.array, observation: np.array) -> float:
        # pad the shorter vector with zeros to match the length of the longer vector SHOULD ONLY BE USED AS A SAFEGUARD, TRUNCATION HAPPENS IN THE FUNCTION
        if len(trace) > len(observation):
            observation = np.pad(observation, (0, len(trace) - len(observation)), 'constant')
        elif len(trace) < len(observation):
            trace = np.pad(trace, (0, len(observation) - len(trace)), 'constant')

        return jaccard(trace, observation)
    
    def _set_difference_loss(self, trace: np.array, observation: np.array) -> float:
        pass # TODO: Implement set difference loss function that is bounded between 0 and 1
    
