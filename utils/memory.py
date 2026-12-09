import random

class HUS():
    def __init__(self, capacity, num_class, threshold=None):
        self.data = [[[], [], [], []] for _ in range(num_class)]
        self.counter = [0] * num_class
        self.capacity = capacity
        self.num_class = num_class
        self.threshold = threshold

    def get_memory(self):
        tmp = [[], [], []]
        for data in self.data:
            feats, cls, do, _ = data
            tmp[0].extend(feats)
            tmp[1].extend(cls)
            tmp[2].extend(do)
        return tmp

    def get_occupancy(self):
        occupancy = 0
        for data in self.data:
            occupancy += len(data[0])
        return occupancy

    def get_occupancy_per_class(self):
        occupancy = [0] * self.num_class
        for i, data in enumerate(self.data):
            occupancy[i] = len(data[0])
        return occupancy

    def get_largest_classes(self):
        occupancy_per_class = self.get_occupancy_per_class()
        max_occupancy = max(occupancy_per_class)
        largest = []
        for i, occupancy in enumerate(occupancy_per_class):
            if occupancy == max_occupancy:
                largest.append(i)
        return largest

    def add_instance(self, instance):
        cls = instance[1]
        self.counter[cls] += 1
        is_add = True

        if self.threshold is not None and instance[3] < self.threshold:
            is_add = False
        elif self.get_occupancy() >= self.capacity:
            is_add = self.remove_instance(cls)

        if is_add:
            for i, dim in enumerate(self.data[cls]):
                dim.append(instance[i])

    def remove_instance(self, cls):
        largest = self.get_largest_classes()
        if cls not in largest:
            largest = random.choice(largest)
            vict = self.get_victim(self.data[largest][3])
            for dim in self.data[largest]:
                dim.pop(vict)
        else:
            vict = self.get_victim(self.data[cls][3])
            for dim in self.data[cls]:
                dim.pop(vict)
        return True

    def get_victim(self, data):
        return random.randrange(0, len(data))

    def set_memory(self, state_dict):  # for tta_attack
        self.data = [[l[:] for l in ls] for ls in state_dict['data']]
        self.counter = state_dict['counter'][:]
        self.capacity = state_dict['capacity']
        self.threshold = state_dict['threshold']

    def save_state_dict(self):
        dic = {'data': [[l[:] for l in ls] for ls in self.data],
               'counter': self.counter[:],
               'capacity': self.capacity,
               'threshold': self.threshold}

        return dic


class FIFO():
    def __init__(self, capacity):
        self.data = [[],[],[]]
        self.capacity = capacity

    def get_memory(self):
        return self.data

    def get_occupancy(self):
        return len(self.data[0])

    def add_instance(self, instance):
        if self.get_occupancy() >= self.capacity:
            self.remove_instance()

        for i in range(len(instance)):
            self.data[i].append(instance[i])

    def remove_instance(self):
        for i in range(len(self.data)):
            self.data[i].pop(0)

    def set_memory(self, state_dict):  # for tta_attack
        self.data = [ls[:] for ls in state_dict['data']]
        if 'capacity' in state_dict.keys():
            self.capacity = state_dict['capacity']

    def save_state_dict(self):
        dic = {'data': [ls[:] for ls in self.data],
               'capacity': self.capacity}
        return dic