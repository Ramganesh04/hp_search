package main

import (
	"context"
	"log"
	"os"
	"path/filepath"

	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
)

// newK8sClient creates a Kubernetes clientset
// Tries in-cluster config first (for when API runs inside K8s)
// Falls back to kubeconfig for local dev
func newK8sClient() *kubernetes.Clientset {
	config, err := rest.InClusterConfig()
	if err != nil {
		// Fall back to kubeconfig for local dev
		kubeconfig := os.Getenv("KUBECONFIG")
		if kubeconfig == "" {
			home, _ := os.UserHomeDir()
			kubeconfig = filepath.Join(home, ".kube", "config")
		}
		config, err = clientcmd.BuildConfigFromFlags("", kubeconfig)
		if err != nil {
			log.Fatalf("Failed to create K8s config: %v", err)
		}
	}

	clientset, err := kubernetes.NewForConfig(config)
	if err != nil {
		log.Fatalf("Failed to create K8s clientset: %v", err)
	}

	return clientset
}

// workerJobSpec builds the full batchv1.Job object for a worker
func workerJobSpec() *batchv1.Job {
	return &batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			GenerateName: "jobs-worker-",
			Labels: map[string]string{
				"app": "jobs-worker",
			},
		},
		Spec: batchv1.JobSpec{
			BackoffLimit:            int32Ptr(2),
			TTLSecondsAfterFinished: int32Ptr(300),
			Template: corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					RestartPolicy:    corev1.RestartPolicyNever,
					RuntimeClassName: strPtr("nvidia"),
					NodeSelector: map[string]string{
						"nvidia.com/gpu": "true",
					},
					Tolerations: []corev1.Toleration{
						{
							Key:      "nvidia.com/gpu",
							Operator: corev1.TolerationOpExists,
							Effect:   corev1.TaintEffectNoSchedule,
						},
					},
					Containers: []corev1.Container{
						{
							Name:  "worker",
							Image: "ghcr.io/ramganesh04/jobs-worker:0.1",
							Env: []corev1.EnvVar{
								{
									Name:  "MONGO_URI",
									Value: getenv("MONGO_URI", "mongodb://jobs-mongo:27017"),
								},
								{
									Name:  "MAX_CONCURRENT",
									Value: getenv("MAX_CONCURRENT", "2"),
								},
								{
									Name:  "POLL_SECONDS",
									Value: getenv("POLL_SECONDS", "5"),
								},
								{
									Name:  "IDLE_EXIT_SECONDS",
									Value: "60",
								},
								{
									Name:  "TRAIN_SCRIPT",
									Value: getenv("TRAIN_SCRIPT", "/app/src/train.py"),
								},
								{
									Name:  "DATASET_PATH",
									Value: getenv("DATASET_PATH", "/app/data"),
								},
							},
							Resources: corev1.ResourceRequirements{
								Limits: corev1.ResourceList{
									"nvidia.com/gpu":      resource.MustParse("1"),
									corev1.ResourceCPU:    resource.MustParse("2"),
									corev1.ResourceMemory: resource.MustParse("4Gi"),
								},
								Requests: corev1.ResourceList{
									"nvidia.com/gpu":      resource.MustParse("1"),
									corev1.ResourceCPU:    resource.MustParse("2"),
									corev1.ResourceMemory: resource.MustParse("2Gi"),
								},
							},
						},
					},
				},
			},
		},
	}
}

// ensureWorkerJob checks if a worker Job is active, spawns one if not
func ensureWorkerJob(clientset *kubernetes.Clientset, namespace string) error {
	ctx := context.Background()

	// List Jobs with label selector
	listOptions := metav1.ListOptions{
		LabelSelector: "app=jobs-worker",
	}

	jobs, err := clientset.BatchV1().Jobs(namespace).List(ctx, listOptions)
	if err != nil {
		return err
	}

	// Check if any Job is active (not Succeeded and not Failed)
	for _, job := range jobs.Items {
		if job.Status.Active > 0 {
			// At least one worker is active
			return nil
		}
	}

	// No active workers, spawn one
	return spawnWorkerJob(clientset, namespace)
}

// spawnWorkerJob creates a new worker Job in the cluster
func spawnWorkerJob(clientset *kubernetes.Clientset, namespace string) error {
	ctx := context.Background()

	jobSpec := workerJobSpec()

	_, err := clientset.BatchV1().Jobs(namespace).Create(ctx, jobSpec, metav1.CreateOptions{})
	if err != nil {
		return err
	}

	log.Printf("Spawned worker Job in namespace %s", namespace)
	return nil
}

// int32Ptr is a helper to convert int32 to *int32
func int32Ptr(i int32) *int32 {
	return &i
}

// strPtr is a helper to convert string to *string
func strPtr(s string) *string {
	return &s
}
