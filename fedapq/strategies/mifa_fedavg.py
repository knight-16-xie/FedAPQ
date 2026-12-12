from .fedavg import FedAvg
from .mifa import MIFA


class MIFAFedAvg(FedAvg):
    def __init__(self, device, args, params):
        super().__init__(device=device, args=args, params=params)
        self.params = params
        self.mifa = None

    def _initialization(self, **kwargs) -> None:
        global_model = kwargs["global_model"]
        self.mifa = MIFA(global_model, self.device, self.args, self.params)

    def _server_train_func(self, cid, rounds, client_list, **kwargs) -> None:
        result = client_list[cid].train()
        train_loss, train_acc = result["train_loss"], result["train_acc"]
        print("[Client {}] loss: {:.4f}, acc: {:.4f}".format(cid, train_loss, train_acc))

        global_model = kwargs["global_model"]
        self.mifa.update_mifa(client=client_list[cid], global_model=global_model, rounds=rounds)

    def _server_agg_func(self, rounds, client_list, active_clients, global_model):
        if self.mifa is None:
            self.mifa = MIFA(global_model, self.device, self.args, self.params)
        return self.mifa.aggregation_mifa(global_model=global_model, rounds=rounds)
