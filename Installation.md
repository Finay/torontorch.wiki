# Installation

torontorch is published to **GitHub Packages** as a Maven artifact. Releases are listed at
<https://github.com/Finay/torontorch/releases>. The release tag becomes the version, so tag `v0.2.1` is
published as `0.2.1`.

```text
groupId:    io.github.finay
artifactId: torontorch
```

## Requirements

| Requirement | Notes |
|---|---|
| JDK 11 or newer | The library targets Java 11. |
| Maven (or Gradle) | Any build tool that can read a Maven repository. |
| A GitHub token with `read:packages` | GitHub Packages requires authentication even for public packages. |
| NVIDIA GPU, driver and CUDA (optional) | Only for `Device.CUDA`. See [Devices](Devices). |

## 1. Get a token

If you use the [GitHub CLI](https://cli.github.com/), add the `read:packages` scope to your login:

```text
gh auth refresh -h github.com -s read:packages
```

Otherwise create a personal access token (classic) with the `read:packages` scope at
<https://github.com/settings/tokens>.

## 2. Tell Maven about the repository

Add the repository and dependency to your `pom.xml`:

```xml
<repositories>
    <repository>
        <id>github</id>
        <url>https://maven.pkg.github.com/Finay/torontorch</url>
    </repository>
</repositories>

<dependencies>
    <dependency>
        <groupId>io.github.finay</groupId>
        <artifactId>torontorch</artifactId>
        <version>0.2.1</version>
    </dependency>
</dependencies>
```

Then give Maven credentials for the `github` server id. Put this in `~/.m2/settings.xml`, or in a project-local
settings file that you pass with `mvn -s settings.xml`:

```xml
<settings>
    <servers>
        <server>
            <id>github</id>
            <username>YOUR_GITHUB_USERNAME</username>
            <password>YOUR_TOKEN</password>
        </server>
    </servers>
</settings>
```

To keep the token out of files, reference environment variables instead:

```xml
<username>${env.GITHUB_ACTOR}</username>
<password>${env.GITHUB_TOKEN}</password>
```

```text
GITHUB_ACTOR=your-username GITHUB_TOKEN=$(gh auth token) mvn -s settings.xml test
```

> **Never commit a token.** The environment-variable form above is safe to commit.

The [torontorch-mnist-demo](https://github.com/Finay/torontorch-mnist-demo) project uses exactly this setup and its
`run.sh` script fills the variables from your `gh` login.

## 3. Check it works

```java
import tensor.Tensor;

public class Hello {
    public static void main(String[] args) {
        Tensor t = new Tensor(new int[]{2, 2}, new float[]{1f, 2f, 3f, 4f});
        System.out.println(java.util.Arrays.toString(t.getShape()));   // [2, 2]
    }
}
```

## Building from source

```text
git clone https://github.com/Finay/torontorch.git
cd torontorch
mvn install
```

`mvn install` also runs checkstyle (see `checkstyle.xml`) and the unit tests. To use your local build from another
project, depend on the version in the source `pom.xml` and omit the GitHub repository.

## Errors you may see

| Message | Cause |
|---|---|
| `status code: 401` or `Unauthorized` | The token is missing or does not have `read:packages`. |
| `status code: 404` | That version has not been published. Check the releases page. |
| `Could not resolve io.github.finay:torontorch` | The repository or the `github` server entry is missing. |

See [Troubleshooting](Troubleshooting) for more.
