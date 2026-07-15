import torch
import lightning as L


# wrapper model to work with captum attributions
class AnalyzeModel(L.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.num_covars = model.model.num_covariates

    def forward(self, x):
        # print(x.shape)
        data = x[:, :-2, :]
        cov = x[:, -2:, 0]
        if self.num_covars > 0:
            if self.num_covars > 2:
                data = x[:, : -self.num_covars, :]
                cov = x[:, -self.num_covars :, 0]
            input = {"x": data, "covariates": cov}
        else:
            input = data
        aux_out_map, _ = self.model(input)
        output = aux_out_map["final"].squeeze(1)
        output_logits = aux_out_map["final_logits"]
        return output_logits

    def training_step(self, batch, batch_idx):
        # data, cov = batch
        # input = {"x": data, "cov": cov}
        return self.model(batch)


class SimpleLayer(L.LightningModule):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)[0]


class SysModelStep1(L.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model
        for i, layer in enumerate(self.model.model.graph_layer_list[:-1]):
            if i == 0:
                self._modules["layer_" + str(i)] = SimpleLayer(
                    self.model.model._modules["graph_layer_0"]
                )
            else:
                self._modules["layer_" + str(i)] = SimpleLayer(
                    self.model.model._modules["graph_layer_" + str(i + 1)]
                )

    def forward(self, x):

        x = self.model.model._modules["gene_layer"](x).squeeze(-1)

        # loop through layers
        for i, layer in enumerate(
            self.model.model.graph_layer_list[:-1]
        ):  # we don't compute importance for last one
            if i == 0 or i == 1:
                # get the output of the first layer
                x = self._modules["layer_" + str(i)](x)
            else:
                # get the output of the next layer
                x += self._modules["layer_" + str(i)](x)

        return x

    def training_step(self, batch, batch_idx):
        # data, cov = batch
        # input = {"x": data, "cov": cov}
        return self.model(batch)


class SysModel(L.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.num_covars = model.model.num_covariates
        self.systems = SysModelStep1(model)

    def forward(self, x):
        if self.num_covars > 0:
            if self.num_covars > 2:
                data = x[:, : -self.num_covars, :]
                cov = x[:, -self.num_covars :, 0]
        else:
            data = x
        final_in = self.systems(data)

        y, hidden = self.model.model._modules[
            "graph_layer_" + str(len(self.model.model.graph_layer_list))
        ](final_in)

        final_input = hidden[:, self.model.model.node_id_mapping[self.model.model.root]]

        if self.model.model.num_covariates > 0:
            covariate_out, _ = self.model.model._modules["covariate_module"](cov)
            final_input = torch.cat((final_input, covariate_out), dim=1)

        output = self.model.model._modules["final_aux_linear_layer"](final_input)
        logits = self.model.model._modules["final_linear_layer_output"](output)
        return logits

    def training_step(self, batch, batch_idx):
        # data, cov = batch
        # input = {"x": data, "cov": cov}
        return self.model(batch)
