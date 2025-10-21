import torch
import torch.nn as nn


# training controller with autoregressive support and checkpoint resume
class Trainer:
    def __init__(self, model, train_loader, val_loader, loss_fn, optimizer,
                 scheduler, device, epochs, callbacks=None, physics_loss_fn=None,
                 config=None, resume_from_checkpoint=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.physics_loss_fn = physics_loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.epochs = epochs
        self.config = config
        self.resume_from_checkpoint = resume_from_checkpoint

        if config:
            self.input_size = config.get('dataset', {}).get('input_size', 8640)
            self.target_size = config.get('dataset', {}).get('target_size', 60)
        else:
            self.input_size = 8640
            self.target_size = 60

        self.callbacks = callbacks if callbacks else []
        for cb in self.callbacks:
            cb.set_trainer(self)

        self.state = {}

        if config and 'physics_loss' in config:
            self.data_loss_weight = config['physics_loss'].get('data_loss_weight', 1.0)
            self.physics_loss_weight = config['physics_loss'].get('physics_loss_weight', 1.0)
            self.physics_loss_start_epoch = config['physics_loss'].get('physics_loss_start_epoch', 1)
            self.physics_loss_start_batch = config['physics_loss'].get('physics_loss_start_batch', 0)
        else:
            self.data_loss_weight = 1.0
            self.physics_loss_weight = 1.0
            self.physics_loss_start_epoch = 1
            self.physics_loss_start_batch = 0

        self.start_epoch = 0
        self.global_batch_count = 0

        if resume_from_checkpoint:
            self._load_checkpoint(resume_from_checkpoint)

    # load training state from a checkpoint file
    def _load_checkpoint(self, checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                if '_metadata' in state_dict:
                    state_dict = {k: v for k, v in state_dict.items() if k != '_metadata'}
                self.model.load_state_dict(state_dict)

            if 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict'] is not None:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            if ('scheduler_state_dict' in checkpoint and
                    checkpoint['scheduler_state_dict'] is not None and
                    self.scheduler is not None):
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            if 'epoch' in checkpoint:
                self.start_epoch = checkpoint['epoch'] + 1

            if 'global_batch_count' in checkpoint:
                self.global_batch_count = checkpoint['global_batch_count']

            if 'best_value' in checkpoint:
                for cb in self.callbacks:
                    if hasattr(cb, 'best_value'):
                        cb.best_value = checkpoint['best_value']
                        break
        except Exception:
            self.start_epoch = 0
            self.global_batch_count = 0

    # invoke a specific callback event on all callbacks
    def _call_callbacks(self, event_name, **kwargs):
        for cb in self.callbacks:
            getattr(cb, event_name)(**kwargs)

    # run one epoch (train or validate)
    def _run_one_epoch(self, dataloader, is_training, epoch):
        self.model.train(is_training)

        total_data_loss = 0.0
        total_physics_loss = 0.0
        total_physics_loss_x = 0.0
        total_physics_loss_y = 0.0
        total_physics_loss_z = 0.0
        total_physics_samples = 0

        use_physics_loss = (self.physics_loss_fn is not None and
                            is_training and
                            self.global_batch_count > self.physics_loss_start_batch)

        total_batches = len(dataloader)
        progress_interval = max(1, total_batches // 5)

        physics_success_count = 0
        physics_fail_count = 0

        progress_data_loss = 0.0
        progress_physics_loss = 0.0
        progress_physics_loss_x = 0.0
        progress_physics_loss_y = 0.0
        progress_physics_loss_z = 0.0
        progress_batches = 0

        with torch.set_grad_enabled(is_training):
            for i, batch in enumerate(dataloader):
                if is_training:
                    self.global_batch_count += 1

                input_seq = batch['input_seq'].to(self.device, non_blocking=True)
                target_seq = batch['target_seq'].to(self.device, non_blocking=True)
                reference_seq = batch['reference_seq'].to(self.device, non_blocking=True)
                time_indices = batch['time_indices'].to(self.device, non_blocking=True)

                current_use_physics_loss = (self.physics_loss_fn is not None and
                                            is_training and
                                            self.global_batch_count > self.physics_loss_start_batch)

                if is_training:
                    self._call_callbacks('on_batch_begin', batch=i)
                    self.optimizer.zero_grad()

                total_loss, data_loss, physics_loss_dict = self._autoregressive_forward_pass(
                    input_seq, target_seq, reference_seq, time_indices,
                    current_use_physics_loss, i
                )

                if is_training:
                    if torch.isnan(total_loss):
                        continue

                    total_loss.backward()

                    has_nan_grad = False
                    for _, param in self.model.named_parameters():
                        if param.grad is not None and torch.isnan(param.grad).any():
                            has_nan_grad = True
                            break
                    if has_nan_grad:
                        self.optimizer.zero_grad()
                        continue

                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                    batch_logs = {
                        'loss': data_loss.item(),
                        'weighted_data_loss': (self.data_loss_weight * data_loss).item(),
                        'total_loss': total_loss.item(),
                        'global_batch_count': self.global_batch_count
                    }

                    if physics_loss_dict and physics_loss_dict['status'] == 'success':
                        batch_logs.update({
                            'physics_loss': physics_loss_dict['total_physics_loss'].item(),
                            'physics_loss_x': physics_loss_dict['physics_loss_x'].item(),
                            'physics_loss_y': physics_loss_dict['physics_loss_y'].item(),
                            'physics_loss_z': physics_loss_dict['physics_loss_z'].item(),
                            'physics_samples': physics_loss_dict['n_samples']
                        })
                        physics_success_count += 1
                    else:
                        physics_fail_count += 1

                    self._call_callbacks('on_batch_end', batch=i, logs=batch_logs)

                total_data_loss += data_loss.item()
                progress_data_loss += data_loss.item()
                progress_batches += 1

                if physics_loss_dict and physics_loss_dict['status'] == 'success':
                    physics_loss_value = physics_loss_dict['total_physics_loss'].item()
                    physics_loss_x_value = physics_loss_dict['physics_loss_x'].item()
                    physics_loss_y_value = physics_loss_dict['physics_loss_y'].item()
                    physics_loss_z_value = physics_loss_dict['physics_loss_z'].item()

                    total_physics_loss += physics_loss_value
                    total_physics_loss_x += physics_loss_x_value
                    total_physics_loss_y += physics_loss_y_value
                    total_physics_loss_z += physics_loss_z_value
                    total_physics_samples += physics_loss_dict['n_samples']

                    progress_physics_loss += physics_loss_value
                    progress_physics_loss_x += physics_loss_x_value
                    progress_physics_loss_y += physics_loss_y_value
                    progress_physics_loss_z += physics_loss_z_value

                if i % progress_interval == 0:
                    progress_data_loss = 0.0
                    progress_physics_loss = 0.0
                    progress_physics_loss_x = 0.0
                    progress_physics_loss_y = 0.0
                    progress_physics_loss_z = 0.0
                    progress_batches = 0

                if i % 50 == 0:
                    torch.cuda.empty_cache()

        processed_batches = len(dataloader)
        avg_data_loss = total_data_loss / processed_batches
        avg_physics_loss = total_physics_loss / processed_batches if total_physics_loss > 0 else 0.0
        avg_physics_loss_x = total_physics_loss_x / processed_batches if total_physics_loss > 0 else 0.0
        avg_physics_loss_y = total_physics_loss_y / processed_batches if total_physics_loss > 0 else 0.0
        avg_physics_loss_z = total_physics_loss_z / processed_batches if total_physics_loss > 0 else 0.0
        avg_physics_samples = total_physics_samples / processed_batches if total_physics_loss > 0 else 0.0

        torch.cuda.empty_cache()

        return {
            'data_loss': avg_data_loss,
            'physics_loss': avg_physics_loss,
            'physics_loss_x': avg_physics_loss_x,
            'physics_loss_y': avg_physics_loss_y,
            'physics_loss_z': avg_physics_loss_z,
            'physics_samples': avg_physics_samples,
            'use_physics_loss': total_physics_loss > 0,
            'physics_success_count': physics_success_count if is_training else 0,
            'physics_fail_count': physics_fail_count if is_training else 0
        }

    # autoregressive forward pass with shift loss and optional physics loss
    def _autoregressive_forward_pass(self, input_seq, target_seq, reference_seq, time_indices, use_physics_loss,
                                     batch_idx):
        input_seq_transposed = input_seq.permute(0, 2, 1)
        output = self.model(input_seq_transposed)
        output_transposed = output.permute(0, 2, 1)

        shift_predictions = output_transposed
        shift_targets = target_seq[:, 1:, :]

        data_loss = self.loss_fn(shift_predictions, shift_targets)
        weighted_data_loss = self.data_loss_weight * data_loss
        total_loss = weighted_data_loss

        physics_loss_dict = None
        if use_physics_loss:
            try:
                physics_loss_dict = self.physics_loss_fn(
                    shift_predictions,
                    reference_seq[:, 1:, :],
                    time_indices[:, 1:],
                    self.config
                )
                if physics_loss_dict['status'] == 'success':
                    weighted_physics_loss = self.physics_loss_weight * physics_loss_dict['total_physics_loss']
                    total_loss = total_loss + weighted_physics_loss
            except Exception:
                pass

        return total_loss, data_loss, physics_loss_dict

    # full training loop with callbacks
    def train(self):
        self._call_callbacks('on_train_begin')

        for epoch in range(self.start_epoch, self.epochs):
            self.state['epoch'] = epoch
            self._call_callbacks('on_epoch_begin', epoch=epoch)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            train_metrics = self._run_one_epoch(self.train_loader, is_training=True, epoch=epoch)

            torch.cuda.empty_cache()

            self.state.update({
                'train_epoch_loss': train_metrics['data_loss'],
                'train_physics_loss': train_metrics['physics_loss'],
                'train_physics_loss_x': train_metrics['physics_loss_x'],
                'train_physics_loss_y': train_metrics['physics_loss_y'],
                'train_physics_loss_z': train_metrics['physics_loss_z'],
                'train_physics_samples': train_metrics['physics_samples'],
                'train_physics_success_count': train_metrics['physics_success_count'],
                'train_physics_fail_count': train_metrics['physics_fail_count']
            })

            val_metrics = self._run_one_epoch(self.val_loader, is_training=False, epoch=epoch)
            self.state['val_loss'] = val_metrics['data_loss']

            torch.cuda.empty_cache()

            if self.scheduler:
                _ = self.scheduler.get_last_lr()

            self._call_callbacks('on_validation_end', logs=self.state)
            self._call_callbacks('on_epoch_end', epoch=epoch, logs=self.state)

        self._call_callbacks('on_train_end')
