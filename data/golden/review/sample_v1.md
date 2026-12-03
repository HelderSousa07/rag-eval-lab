# Golden dataset v1: human review sample

PLANO section 6, step 3. 40 cases drawn from `data/golden/filtered_v1.jsonl` (402 cases), 10 per type, simple random within each type with seed 42 (`uv run python -m rag_eval_lab.golden_funnel sample`). No case was picked by hand.

| type | pool | sampled |
|---|---|---|
| factual | 234 | 10 |
| multi_hop | 63 | 10 |
| cross_lingual | 50 | 10 |
| unanswerable | 55 | 10 |
| total | 402 | 40 |

## How to review

Record `accept` or `reject` for each case in `sample_v1.csv` (column `decision`; `notes` is free text).
Accept a case only if all of these hold:

- **Grounded:** the question can be answered from the listed sections alone (their full text is shown below each case).
- **Self-contained:** the question makes sense without any other context.
- **Realistic:** a developer would ask it.
- **Expected answer:** correct and complete, and supported by the listed sections.
- **multi_hop:** the question needs every listed section; one section alone is not enough.
- **unanswerable:** the corpus does not answer it. The nearest sections the corpus check looked at are shown, but the docs may answer it elsewhere; reject if you know they do.

## Batch decision (PLANO section 6, step 4)

- Acceptance per type: acc(type) = accepted / 10.
- Overall acceptance, weighted by each type's share of the pool: 234/402 × acc(factual) + 63/402 × acc(multi_hop) + 50/402 × acc(cross_lingual) + 55/402 × acc(unanswerable).
- The batch is approved if the overall acceptance is ≥ 85%; the rejected sample cases then leave the set. Below that, the generator or the filter is adjusted and the funnel repeated.

For unanswerable cases the filter score `grounded` is inverted: 5 means the blind judge found that the docs do not answer the question.

Borderline unanswerable cases (the blind corpus check scored them 3 of 5) are marked **borderline**.

---

## fact-0007

- **type:** factual  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How can I handle previous steps before starting my FastAPI application in a container?

**Expected answer:** You can use an "Init Container" in Kubernetes that runs before your app container, or a bash script that runs the previous steps and then starts your application.

**Relevant section:** `deployment/concepts.md#examples-of-previous-steps-strategies`

```text
## Examples of Previous Steps Strategies

This will **depend heavily** on the way you **deploy your system**, and it would probably be connected to the way you start programs, handling restarts, etc.

Here are some possible ideas:

* An "Init Container" in Kubernetes that runs before your app container
* A bash script that runs the previous steps and then starts your application
    * You would still need a way to start/restart *that* bash script, detect errors, etc.

/// tip

I'll give you more concrete examples for doing this with containers in a future chapter: [FastAPI in Containers - Docker](docker.md).

///
```

---

## fact-0031

- **type:** factual  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** What does the relative import `from .routers import items, users` mean in FastAPI?

**Expected answer:** The relative import `from .routers import items, users` in FastAPI means that it starts from the same package as the current module (the `app/` directory), looks for the subpackage `routers` (the `app/routers/` directory), and imports the submodules `items` (the `app/routers/items.py` file) and `users` (the `app/routers/users.py` file).

**Relevant section:** `tutorial/bigger-applications.md#how-the-importing-works`

````text
## How the importing works

The section:

```Python
from .routers import items, users
```

means:

* Starting in the same package that this module (the file `app/main.py`) lives in (the directory `app/`)...
* look for the subpackage `routers` (the directory at `app/routers/`)...
* and from it, import the submodule `items` (the file at `app/routers/items.py`) and `users` (the file at `app/routers/users.py`)...

The module `items` will have a variable `router` (`items.router`). This is the same one we created in the file `app/routers/items.py`, it's an `APIRouter` object.

And then we do the same for the module `users`.

We could also import them like:

```Python
from app.routers import items, users
```

/// note

The first version is a "relative import":

```Python
from .routers import items, users
```

The second version is an "absolute import":

```Python
from app.routers import items, users
```

To learn more about Python Packages and Modules, read [the official Python documentation about Modules](https://docs.python.org/3/tutorial/modules.html).

///
````

---

## fact-0034

- **type:** factual  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How do I render a Jinja2 template in FastAPI?

**Expected answer:** To render a Jinja2 template in FastAPI, import `Jinja2Templates`, create a `templates` object, declare a `Request` parameter in the path operation, and use the `templates` object to render and return a `TemplateResponse` with the template name, request object, and a context dictionary.

**Relevant section:** `advanced/templates.md#using-jinja2templates`

```text
## Using `Jinja2Templates`

* Import `Jinja2Templates`.
* Create a `templates` object that you can reuse later.
* Declare a `Request` parameter in the *path operation* that will return a template.
* Use the `templates` you created to render and return a `TemplateResponse`, pass the name of the template, the request object, and a "context" dictionary with key-value pairs to be used inside of the Jinja2 template.


/// note

Before FastAPI 0.108.0, Starlette 0.29.0, the `name` was the first parameter.

Also, before that, in previous versions, the `request` object was passed as part of the key-value pairs in the context for Jinja2.

///

/// tip

By declaring `response_class=HTMLResponse` the docs UI will be able to know that the response will be HTML.

///

/// note | Technical Details

You could also use `from starlette.templating import Jinja2Templates`.

**FastAPI** provides the same `starlette.templating` as `fastapi.templating` just as a convenience for you, the developer. But most of the available responses come directly from Starlette. The same with `Request` and `StaticFiles`.

///
```

---

## fact-0041

- **type:** factual  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How does the `scope` parameter affect dependencies with `yield` in FastAPI?

**Expected answer:** The `scope` parameter in FastAPI's `Depends` affects when the exit code after `yield` is executed. With `scope="function"`, the exit code runs after the path operation function finishes and before the response is sent. With `scope="request"` (the default), the exit code runs after the response is sent.

**Relevant section:** `advanced/advanced-dependencies.md#dependencies-with-yield-and-scope`

```text
## Dependencies with `yield` and `scope`

In version 0.121.0, FastAPI added support for `Depends(scope="function")` for dependencies with `yield`.

Using `Depends(scope="function")`, the exit code after `yield` is executed right after the *path operation function* is finished, before the response is sent back to the client.

And when using `Depends(scope="request")` (the default), the exit code after `yield` is executed after the response is sent.

You can read more about it in the docs for [Dependencies with `yield` - Early exit and `scope`](../tutorial/dependencies/dependencies-with-yield.md#early-exit-and-scope).
```

---

## fact-0063

- **type:** factual  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How does FastAPI provide autocompletion for the client code?

**Expected answer:** FastAPI provides autocompletion for the client code by generating client code with method suggestions, and it also offers autocompletion for the payload fields based on the models defined in the FastAPI application, such as the `Item` model with fields like `name` and `price`.

**Relevant section:** `advanced/generate-clients.md#using-the-sdk`

```text
## Using the SDK

Now you can import and use the client code. It could look like this, notice that you get autocompletion for the methods:

<img src="/img/tutorial/generate-clients/image02.png">

You will also get autocompletion for the payload to send:

<img src="/img/tutorial/generate-clients/image03.png">

/// tip

Notice the autocompletion for `name` and `price`, that was defined in the FastAPI application, in the `Item` model.

///

You will have inline errors for the data that you send:

<img src="/img/tutorial/generate-clients/image04.png">

The response object will also have autocompletion:

<img src="/img/tutorial/generate-clients/image05.png">
```

---

## fact-0069

- **type:** factual  
- **language:** en  
- **filter scores:** grounded 4, self_contained 5, realistic 5

**Question:** What is the purpose of the `sub` claim in a JWT token when using FastAPI?

**Expected answer:** The `sub` claim in a JWT token, when using FastAPI, is used to identify the subject of the token, typically the user's unique identifier, and it should be a unique string across the entire application.

**Relevant section:** `tutorial/security/oauth2-jwt.md#technical-details-about-the-jwt-subject-sub`

```text
## Technical details about the JWT "subject" `sub`

The JWT specification says that there's a key `sub`, with the subject of the token.

It's optional to use it, but that's where you would put the user's identification, so we are using it here.

JWT might be used for other things apart from identifying a user and allowing them to perform operations directly on your API.

For example, you could identify a "car" or a "blog post".

Then you could add permissions about that entity, like "drive" (for the car) or "edit" (for the blog).

And then, you could give that JWT token to a user (or bot), and they could use it to perform those actions (drive the car, or edit the blog post) without even needing to have an account, just with the JWT token your API generated for that.

Using these ideas, JWT can be used for way more sophisticated scenarios.

In those cases, several of those entities could have the same ID, let's say `foo` (a user `foo`, a car `foo`, and a blog post `foo`).

So, to avoid ID collisions, when creating the JWT token for the user, you could prefix the value of the `sub` key, e.g. with `username:`. So, in this example, the value of `sub` could have been: `username:johndoe`.

The important thing to keep in mind is that the `sub` key should have a unique identifier across the entire application, and it should be a string.
```

---

## fact-0078

- **type:** factual  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How does FastAPI Cloud help with deploying APIs?

**Expected answer:** FastAPI Cloud streamlines the process of deploying APIs by bringing the same developer experience of building apps with FastAPI to deploying them to the cloud, allowing for easy and efficient deployment with minimal effort.

**Relevant section:** `tutorial/first-steps.md#about-fastapi-cloud`

```text
## About FastAPI Cloud

**[FastAPI Cloud](https://fastapicloud.com)** is built by the same author and team behind **FastAPI**.

It streamlines the process of **building**, **deploying**, and **accessing** an API with minimal effort.

It brings the same **developer experience** of building apps with FastAPI to **deploying** them to the cloud. 🎉

FastAPI Cloud is the primary sponsor and funding provider for the *FastAPI and friends* open source projects. ✨
```

---

## fact-0190

- **type:** factual  
- **language:** en  
- **filter scores:** grounded 5, self_contained 4, realistic 4

**Question:** How much RAM does a FastAPI app consume with a 1 GB model and 4 workers?

**Expected answer:** A FastAPI app with a 1 GB model and 4 workers will consume at least 4 GB of RAM.

**Relevant section:** `deployment/concepts.md#server-memory`

```text
## Server Memory

For example, if your code loads a Machine Learning model with **1 GB in size**, when you run one process with your API, it will consume at least 1 GB of RAM. And if you start **4 processes** (4 workers), each will consume 1 GB of RAM. So in total, your API will consume **4 GB of RAM**.

And if your remote server or virtual machine only has 3 GB of RAM, trying to load more than 4 GB of RAM will cause problems. 🚨
```

---

## fact-0223

- **type:** factual  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How can I set a common prefix for multiple path operations in FastAPI using APIRouter?

**Expected answer:** You can set a common prefix for multiple path operations in FastAPI using `APIRouter` by specifying the `prefix` parameter when creating the router. For example, setting `prefix="/items"` will apply this prefix to all path operations defined in that router.

**Relevant section:** `tutorial/bigger-applications.md#another-module-with-apirouter`

````text
## Another module with `APIRouter`

Let's say you also have the endpoints dedicated to handling "items" from your application in the module at `app/routers/items.py`.

You have *path operations* for:

* `/items/`
* `/items/{item_id}`

It's all the same structure as with `app/routers/users.py`.

But we want to be smarter and simplify the code a bit.

We know all the *path operations* in this module have the same:

* Path `prefix`: `/items`.
* `tags`: (just one tag: `items`).
* Extra `responses`.
* `dependencies`: they all need that `X-Token` dependency we created.

So, instead of adding all that to each *path operation*, we can add it to the `APIRouter`.


As the path of each *path operation* has to start with `/`, like in:

```Python hl_lines="1"
@router.get("/{item_id}")
async def read_item(item_id: str): ...
```

...the prefix must not include a final `/`.

So, the prefix in this case is `/items`.

We can also add a list of `tags` and extra `responses` that will be applied to all the *path operations* included in this router.

And we can add a list of `dependencies` that will be added to all the *path operations* in the router and will be executed/solved for each request made to them.

/// tip

Note that, much like [dependencies in *path operation decorators*](dependencies/dependencies-in-path-operation-decorators.md), no value will be passed to your *path operation function*.

///

The end result is that the item paths are now:

* `/items/`
* `/items/{item_id}`

...as we intended.

* They will be marked with a list of tags that contain a single string `"items"`.
    * These "tags" are especially useful for the automatic interactive documentation systems (using OpenAPI).
* All of them will include the predefined `responses`.
* All these *path operations* will have the list of `dependencies` evaluated/executed before them.
    * If you also declare dependencies in a specific *path operation*, **they will be executed too**.
    * The router dependencies are executed first, then the [`dependencies` in the decorator](dependencies/dependencies-in-path-operation-decorators.md), and then the normal parameter dependencies.
    * You can also add [`Security` dependencies with `scopes`](../advanced/security/oauth2-scopes.md).

/// tip

Having `dependencies` in the `APIRouter` can be used, for example, to require authentication for a whole group of *path operations*. Even if the dependencies are not added individually to each one of them.

///

/// tip

The `prefix`, `tags`, `responses`, and `dependencies` parameters are (as in many other cases) just a feature from **FastAPI** to help you avoid code duplication.

///
````

---

## fact-0224

- **type:** factual  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How can I access the Request object directly in FastAPI?

**Expected answer:** In FastAPI, you can access the `Request` object directly by importing it from `starlette.requests` and using it within your route functions, as FastAPI is built on top of Starlette.

**Relevant section:** `advanced/using-request-directly.md#details-about-the-request-object`

```text
## Details about the `Request` object

As **FastAPI** is actually **Starlette** underneath, with a layer of several tools on top, you can use Starlette's [`Request`](https://starlette.dev/requests/) object directly when you need to.

It would also mean that if you get data from the `Request` object directly (for example, read the body) it won't be validated, converted or documented (with OpenAPI, for the automatic API user interface) by FastAPI.

Although any other parameter declared normally (for example, the body with a Pydantic model) would still be validated, converted, annotated, etc.

But there are specific cases where it's useful to get the `Request` object.
```

---

## mhop-0009

- **type:** multi_hop  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How can the `get_current_user` dependency be implemented using the `oauth2_scheme` in FastAPI?

**Expected answer:** The `get_current_user` dependency can be implemented by using the `oauth2_scheme` as a sub-dependency, which provides the `token` as a `str`, allowing the `get_current_user` function to process and retrieve the current user based on that token.

**Relevant section:** `tutorial/security/get-current-user.md#get-current-user`

```text
## Get Current User

In the previous chapter the security system (which is based on the dependency injection system) was giving the *path operation function* a `token` as a `str`:


But that is still not that useful.

Let's make it give us the current user.
```

**Relevant section:** `tutorial/security/get-current-user.md#create-a-get-current-user-dependency`

```text
## Create a `get_current_user` dependency

Let's create a dependency `get_current_user`.

Remember that dependencies can have sub-dependencies?

`get_current_user` will have a dependency with the same `oauth2_scheme` we created before.

The same as we were doing before in the *path operation* directly, our new dependency `get_current_user` will receive a `token` as a `str` from the sub-dependency `oauth2_scheme`:
```

---

## mhop-0010

- **type:** multi_hop  
- **language:** en  
- **filter scores:** grounded 4, self_contained 5, realistic 5

**Question:** How does Pydantic load environment variables from a .env file in FastAPI?

**Expected answer:** Pydantic loads environment variables from a `.env` file by using the `python-dotenv` library, which reads the file and sets the variables as if they were environment variables. In FastAPI, this is achieved by configuring the `Settings` class with `env_file` set to the path of the `.env` file.

**Relevant section:** `advanced/settings.md#reading-a-env-file`

```text
## Reading a `.env` file

If you have many settings that possibly change a lot, maybe in different environments, it might be useful to put them on a file and then read them from it as if they were environment variables.

This practice is common enough that it has a name, these environment variables are commonly placed in a file `.env`, and the file is called a "dotenv".

/// tip

A file starting with a dot (`.`) is a hidden file in Unix-like systems, like Linux and macOS.

But a dotenv file doesn't really have to have that exact filename.

///

Pydantic has support for reading from these types of files using an external library. You can read more at [Pydantic Settings: Dotenv (.env) support](https://pydantic.dev/docs/validation/latest/concepts/pydantic_settings/#dotenv-env-support).

/// tip

For this to work, add `python-dotenv` to your project with `uv add python-dotenv`.

///
```

**Relevant section:** `advanced/settings.md#read-settings-from-env`

```text
## Read settings from `.env`

And then update your `config.py` with:


/// tip

The `model_config` attribute is used just for Pydantic configuration. You can read more at [Pydantic: Concepts: Configuration](https://pydantic.dev/docs/validation/latest/concepts/config/).

///

Here we define the config `env_file` inside of your Pydantic `Settings` class, and set the value to the filename with the dotenv file we want to use.
```

---

## mhop-0020

- **type:** multi_hop  
- **language:** en  
- **filter scores:** grounded 4, self_contained 5, realistic 5

**Question:** How can combining startup and shutdown logic improve resource management in FastAPI?

**Expected answer:** Combining startup and shutdown logic in FastAPI using the `lifespan` feature improves resource management by allowing you to start and finish resource handling in a single, coordinated block, ensuring that resources are properly acquired and released without relying on global variables or separate functions. This approach aligns with the ASGI Lifespan Protocol and provides better control over the lifecycle of resources in your application.

**Relevant section:** `advanced/events.md#startup-and-shutdown-together`

```text
## `startup` and `shutdown` together

There's a high chance that the logic for your *startup* and *shutdown* is connected, you might want to start something and then finish it, acquire a resource and then release it, etc.

Doing that in separate functions that don't share logic or variables together is more difficult as you would need to store values in global variables or similar tricks.

Because of that, it's now recommended to instead use the `lifespan` as explained above.
```

**Relevant section:** `advanced/events.md#technical-details`

```text
## Technical Details

Just a technical detail for the curious nerds. 🤓

Underneath, in the ASGI technical specification, this is part of the [Lifespan Protocol](https://asgi.readthedocs.io/en/latest/specs/lifespan.html), and it defines events called `startup` and `shutdown`.

/// note

You can read more about the Starlette `lifespan` handlers in [Starlette's  Lifespan' docs](https://starlette.dev/lifespan/).

Including how to handle lifespan state that can be used in other areas of your code.

///
```

---

## mhop-0100

- **type:** multi_hop  
- **language:** en  
- **filter scores:** grounded 3, self_contained 5, realistic 5

**Question:** How do I set cookies in a direct Response using FastAPI?

**Expected answer:** To set cookies in a direct Response using FastAPI, create a response object (like `JSONResponse` or `Response`) and use the `set_cookie` method, then return it. For example: `return JSONResponse(content={"message": "ok"}, set_cookie={"key": "value"})`.

**Relevant section:** `advanced/response-cookies.md#return-a-response-directly`

```text
## Return a `Response` directly

You can also create cookies when returning a `Response` directly in your code.

To do that, you can create a response as described in [Return a Response Directly](response-directly.md).

Then set Cookies in it, and then return it:


/// tip

Keep in mind that if you return a response directly instead of using the `Response` parameter, FastAPI will return it directly.

So, you will have to make sure your data is of the correct type. E.g. it is compatible with JSON, if you are returning a `JSONResponse`.

And also that you are not sending any data that should have been filtered by a `response_model`.

///
```

**Relevant section:** `advanced/response-cookies.md#more-info`

```text
## More info

/// note | Technical Details

You could also use `from starlette.responses import Response` or `from starlette.responses import JSONResponse`.

**FastAPI** provides the same `starlette.responses` as `fastapi.responses` just as a convenience for you, the developer. But most of the available responses come directly from Starlette.

And as the `Response` can be used frequently to set headers and cookies, **FastAPI** also provides it at `fastapi.Response`.

///

To see all the available parameters and options, check the [documentation in Starlette](https://starlette.dev/responses/#set-cookie).
```

---

## mhop-0127

- **type:** multi_hop  
- **language:** en  
- **filter scores:** grounded 4, self_contained 5, realistic 5

**Question:** How can headers be set in a FastAPI response using the Response parameter or direct return?

**Expected answer:** Headers can be set in a FastAPI response by either using a `Response` parameter in the path operation function, where headers are set on the temporary response object, or by returning a `Response` directly with headers passed as an additional parameter.

**Relevant section:** `advanced/response-headers.md#use-a-response-parameter`

```text
## Use a `Response` parameter

You can declare a parameter of type `Response` in your *path operation function* (as you can do for cookies).

And then you can set headers in that *temporary* response object.


And then you can return any object you need, as you normally would (a `dict`, a database model, etc).

And if you declared a `response_model`, it will still be used to filter and convert the object you returned.

**FastAPI** will use that *temporary* response to extract the headers (also cookies and status code), and will put them in the final response that contains the value you returned, filtered by any `response_model`.

You can also declare the `Response` parameter in dependencies, and set headers (and cookies) in them.
```

**Relevant section:** `advanced/response-headers.md#return-a-response-directly`

```text
## Return a `Response` directly

You can also add headers when you return a `Response` directly.

Create a response as described in [Return a Response Directly](response-directly.md) and pass the headers as an additional parameter:


/// note | Technical Details

You could also use `from starlette.responses import Response` or `from starlette.responses import JSONResponse`.

**FastAPI** provides the same `starlette.responses` as `fastapi.responses` just as a convenience for you, the developer. But most of the available responses come directly from Starlette.

And as the `Response` can be used frequently to set headers and cookies, **FastAPI** also provides it at `fastapi.Response`.

///
```

---

## mhop-0138

- **type:** multi_hop  
- **language:** en  
- **filter scores:** grounded 4, self_contained 5, realistic 5

**Question:** What distinguishes `HeroPublic` from `HeroCreate` in terms of data handling and field inclusion?

**Expected answer:** `HeroPublic` is used to return data to API clients and includes the fields `id`, `name`, and `age`, with `id` guaranteed to be an `int`. `HeroCreate` is used to validate data from clients when creating a hero and includes the fields `name`, `age`, and `secret_name`, which is not returned to clients.

**Relevant section:** `tutorial/sql-databases.md#heropublic-the-public-data-model`

```text
## `HeroPublic` - the public *data model*

Next, we create a `HeroPublic` model, this is the one that will be **returned** to the clients of the API.

It has the same fields as `HeroBase`, so it won't include `secret_name`.

Finally, the identity of our heroes is protected! 🥷

It also re-declares `id: int`. By doing this, we are making a **contract** with the API clients, so that they can always expect the `id` to be there and to be an `int` (it will never be `None`).

/// tip

Having the return model ensure that a value is always available and always `int` (not `None`) is very useful for the API clients, they can write much simpler code having this certainty.

Also, **automatically generated clients** will have simpler interfaces, so that the developers communicating with your API can have a much better time working with your API. 😎

///

All the fields in `HeroPublic` are the same as in `HeroBase`, with `id` declared as `int` (not `None`):

* `id`
* `name`
* `age`
```

**Relevant section:** `tutorial/sql-databases.md#herocreate-the-data-model-to-create-a-hero`

```text
## `HeroCreate` - the *data model* to create a hero

Now we create a `HeroCreate` model, this is the one that will **validate** the data from the clients.

It has the same fields as `HeroBase`, and it also has `secret_name`.

Now, when the clients **create a new hero**, they will send the `secret_name`, it will be stored in the database, but those secret names won't be returned in the API to the clients.

/// tip

This is how you would handle **passwords**. Receive them, but don't return them in the API.

You would also **hash** the values of the passwords before storing them, **never store them in plain text**.

///

The fields of `HeroCreate` are:

* `name`
* `age`
* `secret_name`
```

---

## mhop-0157

- **type:** multi_hop  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How do multiple FastAPI worker processes avoid port conflicts?

**Expected answer:** Multiple FastAPI worker processes avoid port conflicts by having a single process listen on a specific port and then forwarding the communication to the other worker processes.

**Relevant section:** `deployment/concepts.md#worker-processes-and-ports`

```text
## Worker Processes and Ports

Remember from the docs [About HTTPS](https.md) that only one process can be listening on one combination of port and IP address in a server?

This is still true.

So, to be able to have **multiple processes** at the same time, there has to be a **single process listening on a port** that then transmits the communication to each worker process in some way.
```

**Relevant section:** `deployment/concepts.md#memory-per-process`

```text
## Memory per Process

Now, when the program loads things in memory, for example, a machine learning model in a variable, or the contents of a large file in a variable, all that **consumes a bit of the memory (RAM)** of the server.

And multiple processes normally **don't share any memory**. This means that each running process has its own things, variables, and memory. And if you are consuming a large amount of memory in your code, **each process** will consume an equivalent amount of memory.
```

---

## mhop-0180

- **type:** multi_hop  
- **language:** en  
- **filter scores:** grounded 3, self_contained 5, realistic 4

**Question:** What motivated the development of FastAPI, considering its relation to Django and the limitations of existing tools?

**Expected answer:** The development of FastAPI was motivated by the limitations of existing tools, including Django, which is tightly coupled with relational databases and not optimized for creating APIs for modern frontends or systems, prompting the need for a framework that combines the best ideas from previous tools and leverages Python 3.6+ type hints.

**Relevant section:** `alternatives.md#intro`

```text
## Intro

**FastAPI** wouldn't exist if not for the previous work of others.

There have been many tools created before that have helped inspire its creation.

I have been avoiding the creation of a new framework for several years. First I tried to solve all the features covered by **FastAPI** using many different frameworks, plug-ins, and tools.

But at some point, there was no other option than creating something that provided all these features, taking the best ideas from previous tools, and combining them in the best way possible, using language features that weren't even available before (Python 3.6+ type hints).
```

**Relevant section:** `alternatives.md#django`

```text
## [Django](https://www.djangoproject.com/)

It's the most popular Python framework and is widely trusted. It is used to build systems like Instagram.

It's relatively tightly coupled with relational databases (like MySQL or PostgreSQL), so, having a NoSQL database (like Couchbase, MongoDB, Cassandra, etc) as the main store engine is not very easy.

It was created to generate the HTML in the backend, not to create APIs used by a modern frontend (like React, Vue.js and Angular) or by other systems (like <abbr title="Internet of Things">IoT</abbr> devices) communicating with it.
```

---

## mhop-0223

- **type:** multi_hop  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How does FastAPI's tracing apply to WebSocket spans, and how are they related to HTTP request metrics and disconnect codes?

**Expected answer:** FastAPI's tracing applies to WebSocket spans by creating a span for each WebSocket connection, such as `WS /ws/{room}`, which includes the handler and dependency cleanup. WebSocket spans are separate from HTTP request metrics, and normal WebSocket disconnects with codes `1000` or `1001` do not produce error logs.

**Relevant section:** `advanced/opentelemetry.md#trace-request-operations`

```text
## Trace request operations

By default, request traces include spans for resolving dependencies, running your path operation function, serializing the response, and running each task in FastAPI's `BackgroundTasks`. These spans use the same provider and exporters.

Background task spans remain part of the request's trace. They run after the HTTP response span ends, so they do not increase the measured response time.

To record only the HTTP request span, set `operation_spans` to `False`:
```

**Relevant section:** `advanced/opentelemetry.md#trace-websocket-connections`

```text
## Trace WebSocket connections

Each WebSocket connection has a span such as `WS /ws/{room}`, covering the handler and dependency cleanup. It uses the same providers and settings, including `operation_spans` for dependency resolution and endpoint execution.

HTTP request metrics cover HTTP requests only. Normal WebSocket disconnects with codes `1000` or `1001` do not produce error logs.
```

---

## mhop-0228

- **type:** multi_hop  
- **language:** en  
- **filter scores:** grounded 3, self_contained 5, realistic 4

**Question:** How does FastAPI's WebSocket functionality enable real-time communication in a production environment?

**Expected answer:** FastAPI's WebSocket functionality enables real-time communication in a production environment by allowing the frontend, whether built with a modern framework like React, Vue.js, or Angular, or a native mobile application, to communicate directly with the WebSocket backend. This facilitates bidirectional, real-time data exchange between the client and server.

**Relevant section:** `advanced/websockets.md#in-production`

```text
## In production

In your production system, you probably have a frontend created with a modern framework like React, Vue.js or Angular.

And to communicate using WebSockets with your backend you would probably use your frontend's utilities.

Or you might have a native mobile application that communicates with your WebSocket backend directly, in native code.

Or you might have any other way to communicate with the WebSocket endpoint.

---

But for this example, we'll use a very simple HTML document with some JavaScript, all inside a long string.

This, of course, is not optimal and you wouldn't use it for production.

In production you would have one of the options above.

But it's the simplest way to focus on the server-side of WebSockets and have a working example:
```

**Relevant section:** `advanced/websockets.md#create-a-websocket`

```text
## Create a `websocket`

In your **FastAPI** application, create a `websocket`:


/// note | Technical Details

You could also use `from starlette.websockets import WebSocket`.

**FastAPI** provides the same `WebSocket` directly just as a convenience for you, the developer. But it comes directly from Starlette.

///
```

---

## xl-0003

- **type:** cross_lingual  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** Quais bancos de dados SQL posso usar com FastAPI?

**Expected answer:** Você pode usar qualquer banco de dados SQL suportado pelo SQLAlchemy, como PostgreSQL, MySQL, SQLite, Oracle ou Microsoft SQL Server. SQLite é comumente usado em exemplos simples devido à sua natureza de arquivo único e integração com Python.

**Relevant section:** `tutorial/sql-databases.md#sql-relational-databases`

```text
## SQL (Relational) Databases

**FastAPI** doesn't require you to use a SQL (relational) database. But you can use **any database** that you want.

Here we'll see an example using [SQLModel](https://sqlmodel.tiangolo.com/).

**SQLModel** is built on top of [SQLAlchemy](https://www.sqlalchemy.org/) and Pydantic. It was made by the same author of **FastAPI** to be the perfect match for FastAPI applications that need to use **SQL databases**.

/// tip

You could use any other SQL or NoSQL database library you want (in some cases called <abbr title="Object Relational Mapper: a fancy term for a library where some classes represent SQL tables and instances represent rows in those tables">"ORMs"</abbr>), FastAPI doesn't force you to use anything. 😎

///

As SQLModel is based on SQLAlchemy, you can easily use **any database supported** by SQLAlchemy (which makes them also supported by SQLModel), like:

* PostgreSQL
* MySQL
* SQLite
* Oracle
* Microsoft SQL Server, etc.

In this example, we'll use **SQLite**, because it uses a single file and Python has integrated support. So, you can copy this example and run it as is.

Later, for your production application, you might want to use a database server like **PostgreSQL**.

/// tip

There is an official project generator with **FastAPI** and **PostgreSQL** including a frontend and more tools: [https://github.com/fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template)

///

This is a very simple and short tutorial, if you want to learn about databases in general, about SQL, or more advanced features, go to the [SQLModel docs](https://sqlmodel.tiangolo.com/).
```

---

## xl-0014

- **type:** cross_lingual  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** Como posso aceitar um dicionário com chaves inteiras em FastAPI?

**Expected answer:** Para aceitar um dicionário com chaves inteiras em FastAPI, você pode declarar o corpo como um `dict` com chaves `int` e valores `float`. Dessa forma, o FastAPI converterá automaticamente as chaves de string do JSON (se representarem inteiros) para chaves `int`.

**Relevant section:** `tutorial/body-nested-models.md#bodies-of-arbitrary-dicts`

```text
## Bodies of arbitrary `dict`s

You can also declare a body as a `dict` with keys of some type and values of some other type.

This way, you don't have to know beforehand what the valid field/attribute names are (as would be the case with Pydantic models).

This would be useful if you want to receive keys that you don't already know.

---

Another useful case is when you want to have keys of another type (e.g., `int`).

That's what we are going to see here.

In this case, you would accept any `dict` as long as it has `int` keys with `float` values:


/// tip

Keep in mind that JSON only supports `str` as keys.

But Pydantic has automatic data conversion.

This means that, even though your API clients can only send strings as keys, as long as those strings contain pure integers, Pydantic will convert them and validate them.

And the `dict` you receive as `weights` will actually have `int` keys and `float` values.

///
```

---

## xl-0015

- **type:** cross_lingual  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** Como adiciono dependências ao meu projeto FastAPI usando o uv?

**Expected answer:** Para adicionar dependências ao seu projeto FastAPI usando o `uv`, você pode executar o comando `uv add "fastapi[standard]" pydantic` para instalar o FastAPI junto com suas dependências padrão e o pydantic.

**Relevant section:** `deployment/docker.md#package-requirements`

````text
## Package Requirements

When you manage your project with `uv`, its direct dependencies are declared in `pyproject.toml` and the exact resolved versions are stored in `uv.lock`.

You can add the packages your application needs with:

<div class="termy">

```console
$ uv add "fastapi[standard]" pydantic
---> 100%
```

</div>

/// note

The Dockerfile below uses `pip` inside the container. You can export the locked dependencies from your uv project to the `requirements.txt` format it expects:

<div class="termy">

```console
$ uv export --format requirements-txt --no-dev --no-emit-project --output-file requirements.txt
```

</div>

The generated `requirements.txt` is an export for the container build. Continue managing dependencies with `uv add` and regenerate it when `uv.lock` changes.

///
````

---

## xl-0016

- **type:** cross_lingual  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 4, realistic 5

**Question:** Como o FastAPI foi testado para ferramentas de desenvolvimento?

**Expected answer:** FastAPI foi testado com os principais editores Python, especificamente PyCharm, VS Code e editores baseados no Jedi, que cobrem cerca de 80% dos desenvolvedores Python de acordo com a Pesquisa de Desenvolvedores Python. Esses testes garantiram que FastAPI ofereça uma boa experiência de desenvolvimento em ferramentas amplamente utilizadas.

**Relevant section:** `history-design-future.md#design`

```text
## Design

Then I spent some time designing the developer "API" I wanted to have as a user (as a developer using FastAPI).

I tested several ideas in the most popular Python editors: PyCharm, VS Code, Jedi based editors.

By the last [Python Developer Survey](https://www.jetbrains.com/research/python-developers-survey-2018/#development-tools), that covers about 80% of the users.

It means that **FastAPI** was specifically tested with the editors used by 80% of the Python developers. And as most of the other editors tend to work similarly, all its benefits should work for virtually all editors.

That way I could find the best ways to reduce code duplication as much as possible, to have completion everywhere, type and error checks, etc.

All in a way that provided the best development experience for all the developers.
```

---

## xl-0033

- **type:** cross_lingual  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 4, realistic 5

**Question:** Como declaro validações numéricas no FastAPI?

**Expected answer:** Para declarar validações numéricas no FastAPI, você pode utilizar os parâmetros `gt`, `ge`, `lt` e `le` ao utilizar classes como `Query` ou `Path`. Esses parâmetros representam maior que, maior ou igual, menor que e menor ou igual, respectivamente.

**Relevant section:** `tutorial/path-params-numeric-validations.md#recap`

```text
## Recap

With `Query`, `Path` (and others you haven't seen yet) you can declare metadata and string validations in the same ways as with [Query Parameters and String Validations](query-params-str-validations.md).

And you can also declare numeric validations:

* `gt`: `g`reater `t`han
* `ge`: `g`reater than or `e`qual
* `lt`: `l`ess `t`han
* `le`: `l`ess than or `e`qual

/// note

`Query`, `Path`, and other classes you will see later are subclasses of a common `Param` class.

All of them share the same parameters for additional validation and metadata you have seen.

///

/// note | Technical Details

When you import `Query`, `Path` and others from `fastapi`, they are actually functions.

That when called, return instances of classes of the same name.

So, you import `Query`, which is a function. And when you call it, it returns an instance of a class also named `Query`.

These functions are there (instead of just using the classes directly) so that your editor doesn't mark errors about their types.

That way you can use your normal editor and coding tools without having to add custom configurations to disregard those errors.

///
```

---

## xl-0040

- **type:** cross_lingual  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** Como o FastAPI lida com dados JSON em requisições?

**Expected answer:** FastAPI lê o corpo da requisição como JSON, converte os tipos correspondentes, se necessário, valida os dados e fornece os dados recebidos no parâmetro `item` com suporte a tipos e recursos do editor.

**Relevant section:** `tutorial/body.md#results`

```text
## Results

With just that Python type declaration, **FastAPI** will:

* Read the body of the request as JSON.
* Convert the corresponding types (if needed).
* Validate the data.
    * If the data is invalid, it will return a nice and clear error, indicating exactly where and what was the incorrect data.
* Give you the received data in the parameter `item`.
    * As you declared it in the function to be of type `Item`, you will also have all the editor support (completion, etc) for all of the attributes and their types.
* Generate [JSON Schema](https://json-schema.org) definitions for your model, you can also use them anywhere else you like if it makes sense for your project.
* Those schemas will be part of the generated OpenAPI schema, and used by the automatic documentation <abbr title="User Interfaces">UIs</abbr>.
```

---

## xl-0042

- **type:** cross_lingual  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** Como o FastAPI trata parâmetros de consulta booleanos?

**Expected answer:** FastAPI converte parâmetros de consulta como `1`, `True`, `true`, `on`, `yes` (e suas variações de caso) para `True`, e `0`, `false`, `off`, `no` (e suas variações de caso) para `False`. Se o parâmetro for omitido, ele usa o valor padrão `False`. Um valor vazio ou um valor não reconhecido resulta em um erro de validação `422`.

**Relevant section:** `tutorial/query-params.md#query-parameter-type-conversion`

````text
## Query parameter type conversion

You can also declare `bool` types, and they will be converted:


In this case, if you go to:

```
http://127.0.0.1:8000/items/foo?short=1
```

or

```
http://127.0.0.1:8000/items/foo?short=True
```

or

```
http://127.0.0.1:8000/items/foo?short=true
```

or

```
http://127.0.0.1:8000/items/foo?short=on
```

or

```
http://127.0.0.1:8000/items/foo?short=yes
```

or any other case variation (uppercase, first letter in uppercase, etc), your function will see the parameter `short` with a `bool` value of `True`.

Values such as `0`, `false`, `off`, and `no` (including case variations) are converted to `False`.

If `short` is omitted, **FastAPI** uses its default value, which is `False` in this example.

An empty value (`?short=`) or an unrecognized value (for example, `?short=maybe`) produces a `422` validation error.
````

---

## xl-0043

- **type:** cross_lingual  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 4, realistic 5

**Question:** Como posso desempacotar um dicionário em FastAPI ao criar um modelo?

**Expected answer:** Em FastAPI, você pode desempacotar um dicionário ao criar um modelo usando o operador `**`. Por exemplo, se você tem um dicionário `user_dict`, pode passá-lo para um modelo como `UserInDB(**user_dict)`, o que desempacotará o dicionário em argumentos de palavra-chave.

**Relevant section:** `tutorial/extra-models.md#unpacking-a-dict`

````text
## Unpacking a `dict`

If we take a `dict` like `user_dict` and pass it to a function (or class) with `**user_dict`, Python will "unpack" it. It will pass the keys and values of the `user_dict` directly as key-value arguments.

So, continuing with the `user_dict` from above, writing:

```Python
UserInDB(**user_dict)
```

would result in something equivalent to:

```Python
UserInDB(
    username="john",
    password="secret",
    email="john.doe@example.com",
    full_name=None,
)
```

Or more exactly, using `user_dict` directly, with whatever contents it might have in the future:

```Python
UserInDB(
    username=user_dict["username"],
    password=user_dict["password"],
    email=user_dict["email"],
    full_name=user_dict["full_name"],
)
```
````

---

## xl-0046

- **type:** cross_lingual  
- **language:** pt  
- **filter scores:** grounded 4, self_contained 5, realistic 4

**Question:** Como o Webargs se relaciona com o FastAPI?

**Expected answer:** Webargs foi inspirado pelo FastAPI para ter validação automática dos dados das requisições de entrada, e ambos os ferramentas usam Marshmallow para validação de dados.

**Relevant section:** `alternatives.md#webargs`

```text
## [Webargs](https://webargs.readthedocs.io/en/latest/)

Another big feature required by APIs is <dfn title="reading and converting to Python data">parsing</dfn> data from incoming requests.

Webargs is a tool that was made to provide that on top of several frameworks, including Flask.

It uses Marshmallow underneath to do the data validation. And it was created by the same developers.

It's a great tool and I have used it a lot too, before having **FastAPI**.

/// note

Webargs was created by the same Marshmallow developers.

///

/// tip | Inspired **FastAPI** to

Have automatic validation of incoming request data.

///
```

---

## xl-0049

- **type:** cross_lingual  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 4, realistic 5

**Question:** Qual é o propósito do Guia do Usuário Avançado no FastAPI?

**Expected answer:** O propósito do Guia do Usuário Avançado no FastAPI é aprofundar os conceitos apresentados no Tutorial - Guia do Usuário, ensinar recursos adicionais e permitir que você extenda sua aplicação de diferentes formas, dependendo das suas necessidades.

**Relevant section:** `tutorial/index.md#advanced-user-guide`

```text
## Advanced User Guide

There is also an **Advanced User Guide** that you can read later after this **Tutorial - User Guide**.

The **Advanced User Guide** builds on this one, uses the same concepts, and teaches you some extra features.

But you should first read the **Tutorial - User Guide** (what you are reading right now).

It's designed so that you can build a complete application with just the **Tutorial - User Guide**, and then extend it in different ways, depending on your needs, using some of the additional ideas from the **Advanced User Guide**.
```

---

## unans-0001

- **type:** unanswerable  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How do I enable the built-in admin panel in FastAPI?

**Expected answer:** The FastAPI documentation does not cover this.

**Corpus check:** blind judge score 1 of 5 that the docs answer it (raw 1); verdict: not answered. Judge's reason: The passages do not mention or explain how to enable a built-in admin panel in FastAPI. They discuss installation, CLI usage, routing, file structure, and proxy headers, but not an admin panel feature.

Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):

<details><summary><code>editor-support.md#ai-coding-agents</code></summary>

```text
## AI coding agents

See [Develop with AI](ai-development.md) to install and use the official FastAPI skill.
```

</details>

<details><summary><code>index.md#installation</code></summary>

````text
## Installation

First, [install `uv`](https://docs.astral.sh/uv/getting-started/installation/), and then add FastAPI to your project:

<div class="termy">

```console
$ uv add "fastapi[standard]"

---> 100%
```

</div>

**Note**: Make sure you put `"fastapi[standard]"` in quotes to ensure it works in all terminals.

If you prefer to use `pip`, install `fastapi[standard]` inside a virtual environment. See the [installation guide](tutorial/#install-fastapi) for the alternative steps.
````

</details>

<details><summary><code>fastapi-cli.md#fastapi-cli</code></summary>

````text
## FastAPI CLI

**FastAPI <abbr title="command line interface">CLI</abbr>** is a command line program that you can use to serve your FastAPI app, manage your FastAPI project, and more.

When you add FastAPI to your project (e.g. with `uv add "fastapi[standard]"`), it comes with a command line program you can run in the terminal.

To run your FastAPI app for development, you can use the `fastapi dev` command:

<div class="termy">

```console
$ <font color="#4E9A06">fastapi</font> dev

  <span style="background-color:#009485"><font color="#D3D7CF"> FastAPI </font></span>  Starting development server 🚀

             Searching for package file structure from directories with
             <font color="#3465A4">__init__.py</font> files
             Importing from <font color="#75507B">/home/user/code/</font><font color="#AD7FA8">awesomeapp</font>

   <span style="background-color:#007166"><font color="#D3D7CF"> module </font></span>  🐍 main.py

     <span style="background-color:#007166"><font color="#D3D7CF"> code </font></span>  Importing the FastAPI app object from the module with the
             following code:

             <u style="text-decoration-style:solid">from </u><u style="text-decoration-style:solid"><b>main</b></u><u style="text-decoration-style:solid"> import </u><u style="text-decoration-style:solid"><b>app</b></u>

      <span style="background-color:#007166"><font color="#D3D7CF"> app </font></span>  Using import string: <font color="#3465A4">main:app</font>

   <span style="background-color:#007166"><font color="#D3D7CF"> server </font></span>  Server started at <font color="#729FCF"><u style="text-decoration-style:solid">http://127.0.0.1:8000</u></font>
   <span style="background-color:#007166"><font color="#D3D7CF"> server </font></span>  Documentation at <font color="#729FCF"><u style="text-decoration-style:solid">http://127.0.0.1:8000/docs</u></font>

      <span style="background-color:#007166"><font color="#D3D7CF"> tip </font></span>  Running in development mode, for production use:
             <b>fastapi run</b>

             Logs:

     <span style="background-color:#007166"><font color="#D3D7CF"> INFO </font></span>  Will watch for changes in these directories:
             <b>[</b><font color="#4E9A06">&apos;/home/user/code/awesomeapp&apos;</font><b>]</b>
     <span style="background-color:#007166"><font color="#D3D7CF"> INFO </font></span>  Uvicorn running on <font color="#729FCF"><u style="text-decoration-style:solid">http://127.0.0.1:8000</u></font> <b>(</b>Press CTRL+C to
             quit<b>)</b>
     <span style="background-color:#007166"><font color="#D3D7CF"> INFO </font></span>  Started reloader process <b>[</b><font color="#34E2E2"><b>383138</b></font><b>]</b> using WatchFiles
     <span style="background-color:#007166"><font color="#D3D7CF"> INFO </font></span>  Started server process <b>[</b><font color="#34E2E2"><b>383153</b></font><b>]</b>
     <span style="background-color:#007166"><font color="#D3D7CF"> INFO </font></span>  Waiting for application startup.
     <span style="background-color:#007166"><font color="#D3D7CF"> INFO </font></span>  Application startup complete.
```

</div>

/// tip

For production you would use `fastapi run` instead of `fastapi dev`. 🚀

///

Internally, **FastAPI CLI** uses [Uvicorn](https://uvicorn.dev), a high-performance, production-ready, ASGI server. 😎

The `fastapi` CLI will try to detect automatically the FastAPI app to run, assuming it's an object called `app` in a file `main.py` (or a couple other variants).

But you can configure explicitly the app to use.
````

</details>

<details><summary><code>deployment/manually.md#install-the-server-program</code></summary>

````text
## Install the Server Program

When you install FastAPI, it comes with a production server, Uvicorn, and you can start it with the `fastapi run` command.

But you can also install an ASGI server manually.

Add the server application to your project.

For example, to install Uvicorn:

<div class="termy">

```console
$ uv add "uvicorn[standard]"

---> 100%
```

</div>

A similar process would apply to any other ASGI server program.

/// tip

By adding the `standard`, Uvicorn will install and use some recommended extra dependencies.

That includes `uvloop`, the high-performance drop-in replacement for `asyncio`, that provides the big concurrency performance boost.

When you add FastAPI with something like `uv add "fastapi[standard]"` you already get `uvicorn[standard]` as well.

///
````

</details>

<details><summary><code>alternatives.md#used-by-fastapi</code></summary>

```text
## Used by **FastAPI**


```

</details>

<details><summary><code>tutorial/bigger-applications.md#include-an-apirouter-with-a-custom-prefix-tags-responses-and-dependencies</code></summary>

```text
## Include an `APIRouter` with a custom `prefix`, `tags`, `responses`, and `dependencies`

Now, let's imagine your organization gave you the `app/internal/admin.py` file.

It contains an `APIRouter` with some admin *path operations* that your organization shares between several projects.

For this example it will be super simple. But let's say that because it is shared with other projects in the organization, we cannot modify it and add a `prefix`, `dependencies`, `tags`, etc. directly to the `APIRouter`:


But we still want to set a custom `prefix` when including the `APIRouter` so that all its *path operations* start with `/admin`, we want to secure it with the `dependencies` we already have for this project, and we want to include `tags` and `responses`.

We can declare all that without having to modify the original `APIRouter` by passing those parameters to `app.include_router()`:


That way, the original `APIRouter` will stay unmodified, so we can still share that same `app/internal/admin.py` file with other projects in the organization.

The result is that in our app, each of the *path operations* from the `admin` module will have:

* The prefix `/admin`.
* The tag `admin`.
* The dependency `get_token_header`.
* The response `418`. 🍵

But that will only affect that `APIRouter` in our app, not in any other code that uses it.

So, for example, other projects could use the same `APIRouter` with a different authentication method.
```

</details>

<details><summary><code>tutorial/bigger-applications.md#an-example-file-structure</code></summary>

````text
## An example file structure

Let's say you have a file structure like this:

```
.
├── app
│   ├── __init__.py
│   ├── main.py
│   ├── dependencies.py
│   └── routers
│   │   ├── __init__.py
│   │   ├── items.py
│   │   └── users.py
│   └── internal
│       ├── __init__.py
│       └── admin.py
```

/// tip

There are several `__init__.py` files: one in each directory or subdirectory.

This is what allows importing code from one file into another.

For example, in `app/main.py` you could have a line like:

```
from app.routers import items
```

///

* The `app` directory contains everything. And it has an empty file `app/__init__.py`, so it is a "Python package" (a collection of "Python modules"): `app`.
* It contains an `app/main.py` file. As it is inside a Python package (a directory with a file `__init__.py`), it is a "module" of that package: `app.main`.
* There's also an `app/dependencies.py` file, just like `app/main.py`, it is a "module": `app.dependencies`.
* There's a subdirectory `app/routers/` with another file `__init__.py`, so it's a "Python subpackage": `app.routers`.
* The file `app/routers/items.py` is inside a package, `app/routers/`, so, it's a submodule: `app.routers.items`.
* The same with `app/routers/users.py`, it's another submodule: `app.routers.users`.
* There's also a subdirectory `app/internal/` with another file `__init__.py`, so it's another "Python subpackage": `app.internal`.
* And the file `app/internal/admin.py` is another submodule: `app.internal.admin`.

<img src="/img/tutorial/bigger-applications/package.drawio.svg">

The same file structure with comments:

```bash
.
├── app                  # "app" is a Python package
│   ├── __init__.py      # this file makes "app" a "Python package"
│   ├── main.py          # "main" module, e.g. import app.main
│   ├── dependencies.py  # "dependencies" module, e.g. import app.dependencies
│   └── routers          # "routers" is a "Python subpackage"
│   │   ├── __init__.py  # makes "routers" a "Python subpackage"
│   │   ├── items.py     # "items" submodule, e.g. import app.routers.items
│   │   └── users.py     # "users" submodule, e.g. import app.routers.users
│   └── internal         # "internal" is a "Python subpackage"
│       ├── __init__.py  # makes "internal" a "Python subpackage"
│       └── admin.py     # "admin" submodule, e.g. import app.internal.admin
```
````

</details>

<details><summary><code>editor-support.md#setup-and-installation</code></summary>

```text
## Setup and Installation

The **FastAPI Extension** is available for both [VS Code](https://code.visualstudio.com/) and [Cursor](https://www.cursor.com/). It can be installed directly from the Extensions panel in each editor by searching for "FastAPI" and selecting the extension published by **FastAPI Labs**. The extension also works in browser-based editors such as [vscode.dev](https://vscode.dev) and [github.dev](https://github.dev).
```

</details>

<details><summary><code>help-fastapi.md#try-fastapi-cloud</code></summary>

```text
## Try FastAPI Cloud

The main funding for FastAPI and friends comes from [**FastAPI Cloud**](https://fastapicloud.com), a platform to deploy FastAPI applications in a simple and fast way, with a single command, `fastapi deploy`.

FastAPI Cloud is built by the same team behind FastAPI. You can try it and consider it for your projects.
```

</details>

<details><summary><code>advanced/behind-a-proxy.md#enable-proxy-forwarded-headers</code></summary>

````text
## Enable Proxy Forwarded Headers

You can start FastAPI CLI with the *CLI Option* `--forwarded-allow-ips` and pass the IP addresses that should be trusted to read those forwarded headers.

If you set it to `--forwarded-allow-ips="*"` it would trust all the incoming IPs.

If your **server** is behind a trusted **proxy** and only the proxy talks to it, this would make it accept whatever is the IP of that **proxy**.

<div class="termy">

```console
$ uv run fastapi run --forwarded-allow-ips="*"
```

</div>
````

</details>

---

## unans-0011

- **type:** unanswerable  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** What are the best practices for using a distributed cache with FastAPI applications?

**Expected answer:** The FastAPI documentation does not cover this.

**Corpus check:** blind judge score 1 of 5 that the docs answer it (raw 1); verdict: not answered. Judge's reason: The passages discuss general deployment concepts, Docker, FastAPI Cloud, and caching the OpenAPI schema. None of the passages provide specific best practices or guidance on using a 'distributed cache' (like Redis or Memcached) with FastAPI applications. The question is highly specific to distributed systems architecture, which is not covered.

Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):

<details><summary><code>deployment/concepts.md#deployments-concepts</code></summary>

```text
## Deployments Concepts

When deploying a **FastAPI** application, or actually, any type of web API, there are several concepts that you probably care about, and using them you can find the **most appropriate** way to **deploy your application**.

Some of the important concepts are:

* Security - HTTPS
* Running on startup
* Restarts
* Replication (the number of processes running)
* Memory
* Previous steps before starting

We'll see how they would affect **deployments**.

In the end, the ultimate objective is to be able to **serve your API clients** in a way that is **secure**, to **avoid disruptions**, and to use the **compute resources** (for example remote servers/virtual machines) as efficiently as possible. 🚀

I'll tell you a bit more about these **concepts** here, and that would hopefully give you the **intuition** you would need to decide how to deploy your API in very different environments, possibly even in **future** ones that don't exist yet.

By considering these concepts, you will be able to **evaluate and design** the best way to deploy **your own APIs**.

In the next chapters, I'll give you more **concrete recipes** to deploy FastAPI applications.

But for now, let's check these important **conceptual ideas**. These concepts also apply to any other type of web API. 💡
```

</details>

<details><summary><code>deployment/docker.md#fastapi-in-containers-docker</code></summary>

````text
## FastAPI in Containers - Docker

When deploying FastAPI applications a common approach is to build a **Linux container image**. It's normally done using [**Docker**](https://www.docker.com/). You can then deploy that container image in one of a few possible ways.

Using Linux containers has several advantages including **security**, **replicability**, **simplicity**, and others.

/// tip

In a hurry and already know this stuff? Jump to the [`Dockerfile` below 👇](#build-a-docker-image-for-fastapi).

///

<details>
<summary>Dockerfile Preview 👀</summary>

```Dockerfile
FROM python:3.14

WORKDIR /code

COPY ./requirements.txt /code/requirements.txt

RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

COPY ./app /code/app

CMD ["fastapi", "run", "app/main.py", "--port", "80"]

# If running behind a proxy like Nginx or Traefik add --proxy-headers
# CMD ["fastapi", "run", "app/main.py", "--port", "80", "--proxy-headers"]
```

</details>
````

</details>

<details><summary><code>deployment/index.md#deployment-strategies</code></summary>

```text
## Deployment Strategies

There are several ways to do it depending on your specific use case and the tools that you use.

You could **deploy a server** yourself using a combination of tools, you could use a **cloud service** that does part of the work for you, or other possible options.

For example, we, the team behind FastAPI, built [**FastAPI Cloud**](https://fastapicloud.com), to make deploying FastAPI apps to the cloud as streamlined as possible, with the same developer experience of working with FastAPI.

I will show you some of the main concepts you should probably keep in mind when deploying a **FastAPI** application (although most of it applies to any other type of web application).

You will see more details to keep in mind and some of the techniques to do it in the next sections. ✨
```

</details>

<details><summary><code>tutorial/server-sent-events.md#technical-details</code></summary>

```text
## Technical Details

FastAPI implements some SSE best practices out of the box.

* Send a **"keep alive" `ping` comment** every 15 seconds when there hasn't been any message, to prevent some proxies from closing the connection, as suggested in the [HTML specification: Server-Sent Events](https://html.spec.whatwg.org/multipage/server-sent-events.html#authoring-notes).
* Set the `Cache-Control: no-cache` header to **prevent caching** of the stream.
* Set a special header `X-Accel-Buffering: no` to **prevent buffering** in some proxies like Nginx.

You don't have to do anything about it, it works out of the box. 🤓
```

</details>

<details><summary><code>help-fastapi.md#try-fastapi-cloud</code></summary>

```text
## Try FastAPI Cloud

The main funding for FastAPI and friends comes from [**FastAPI Cloud**](https://fastapicloud.com), a platform to deploy FastAPI applications in a simple and fast way, with a single command, `fastapi deploy`.

FastAPI Cloud is built by the same team behind FastAPI. You can try it and consider it for your projects.
```

</details>

<details><summary><code>how-to/extending-openapi.md#cache-the-openapi-schema</code></summary>

```text
## Cache the OpenAPI schema

You can use the property `.openapi_schema` as a "cache", to store your generated schema.

That way, your application won't have to generate the schema every time a user opens your API docs.

It will be generated only once, and then the same cached schema will be used for the next requests.
```

</details>

<details><summary><code>history-design-future.md#alternatives</code></summary>

```text
## Alternatives

I have been creating APIs with complex requirements for several years (Machine Learning, distributed systems, asynchronous jobs, NoSQL databases, etc), leading several teams of developers.

As part of that, I needed to investigate, test and use many alternatives.

The history of **FastAPI** is in great part the history of its predecessors.

As said in the section [Alternatives](alternatives.md):

<blockquote markdown="1">

**FastAPI** wouldn't exist if not for the previous work of others.

There have been many tools created before that have helped inspire its creation.

I have been avoiding the creation of a new framework for several years. First I tried to solve all the features covered by **FastAPI** using many different frameworks, plug-ins, and tools.

But at some point, there was no other option than creating something that provided all these features, taking the best ideas from previous tools, and combining them in the best way possible, using language features that weren't even available before (Python 3.6+ type hints).

</blockquote>
```

</details>

<details><summary><code>advanced/events.md#sub-applications</code></summary>

```text
## Sub Applications

🚨 Keep in mind that these lifespan events (startup and shutdown) will only be executed for the main application, not for [Sub Applications - Mounts](sub-applications.md).
```

</details>

<details><summary><code>deployment/server-workers.md#containers-and-docker</code></summary>

```text
## Containers and Docker

In the next chapter about [FastAPI in Containers - Docker](docker.md) I'll explain some strategies you could use to handle the other **deployment concepts**.

I'll show you how to **build your own image from scratch** to run a single Uvicorn process. It is a simple process and is probably what you would want to do when using a distributed container management system like **Kubernetes**.
```

</details>

---

## unans-0016

- **type:** unanswerable  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** How do I configure FastAPI to automatically reload settings from a remote config server during development?

**Expected answer:** The FastAPI documentation does not cover this.

**Corpus check:** blind judge score 1 of 5 that the docs answer it (raw 1); verdict: not answered. Judge's reason: The passages discuss auto-reloading in development mode (`fastapi dev`), environment variables, and configuration files (like reading from `.env`), but they do not provide any information or procedure on how to configure FastAPI to automatically reload settings from a *remote config server*.

Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):

<details><summary><code>fastapi-cli.md#fastapi-dev</code></summary>

```text
## `fastapi dev`

Running `fastapi dev` initiates development mode.

By default, **auto-reload** is enabled, automatically reloading the server when you make changes to your code. This is resource-intensive and could be less stable than when it's disabled. You should only use it for development. It also listens on the IP address `127.0.0.1`, which is the IP for your machine to communicate with itself alone (`localhost`).

Before importing your app, `fastapi dev` sets the `FASTAPI_ENV` environment variable to `development`. If `FASTAPI_ENV` is already set, its existing value is preserved. This lets app startup code choose development-friendly behavior while allowing you to provide an app-specific environment such as `staging`.

The conventional `FASTAPI_ENV` values are `development` and `production`. `fastapi run` currently leaves `FASTAPI_ENV` unchanged, so set it explicitly if your app needs to detect production mode.
```

</details>

<details><summary><code>fastapi-cli.md#fastapi-run</code></summary>

```text
## `fastapi run`

Executing `fastapi run` starts FastAPI in production mode.

By default, **auto-reload** is disabled. It also listens on the IP address `0.0.0.0`, which means all the available IP addresses, this way it will be publicly accessible to anyone that can communicate with the machine. This is how you would normally run it in production, for example, in a container.

In most cases you would (and should) have a "termination proxy" handling HTTPS for you on top, this will depend on how you deploy your application, your provider might do this for you, or you might need to set it up yourself.

/// tip

You can learn more about it in the [deployment documentation](deployment/index.md).

///
```

</details>

<details><summary><code>how-to/configure-swagger-ui.md#change-default-swagger-ui-parameters</code></summary>

```text
## Change Default Swagger UI Parameters

FastAPI includes some default configuration parameters appropriate for most of the use cases.

It includes these default configurations:


You can override any of them by setting a different value in the argument `swagger_ui_parameters`.

For example, to disable `deepLinking` you could pass these settings to `swagger_ui_parameters`:
```

</details>

<details><summary><code>index.md#example-upgrade</code></summary>

````text
## Example upgrade

Now modify the file `main.py` to receive a body from a `PUT` request.

Declare the body using standard Python types, thanks to Pydantic.

```Python hl_lines="2  7-10 23-25"
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Item(BaseModel):
    name: str
    price: float
    is_offer: bool | None = None


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = None):
    return {"item_id": item_id, "q": q}


@app.put("/items/{item_id}")
def update_item(item_id: int, item: Item):
    return {"item_name": item.name, "item_id": item_id}
```

The `fastapi dev` server should reload automatically.
````

</details>

<details><summary><code>advanced/behind-a-proxy.md#additional-servers</code></summary>

````text
## Additional servers

/// warning

This is a more advanced use case. Feel free to skip it.

///

By default, **FastAPI** will create a `server` in the OpenAPI schema with the URL for the `root_path`.

But you can also provide other alternative `servers`, for example if you want *the same* docs UI to interact with both a staging and a production environment.

If you pass a custom list of `servers` and there's a `root_path` (because your API lives behind a proxy), **FastAPI** will insert a "server" with this `root_path` at the beginning of the list.

For example, using the same `fastapi run --root-path /api/v1` server configuration:


Will generate an OpenAPI schema like:

```JSON hl_lines="5-7"
{
    "openapi": "3.1.0",
    // More stuff here
    "servers": [
        {
            "url": "/api/v1"
        },
        {
            "url": "https://stag.example.com",
            "description": "Staging environment"
        },
        {
            "url": "https://prod.example.com",
            "description": "Production environment"
        }
    ],
    "paths": {
            // More stuff here
    }
}
```

/// tip

Notice the auto-generated server with a `url` value of `/api/v1`, taken from the `root_path`.

///

In the docs UI at [http://127.0.0.1:9999/api/v1/docs](http://127.0.0.1:9999/api/v1/docs) it would look like:

<img src="/img/tutorial/behind-a-proxy/image03.png">

/// tip

The docs UI will interact with the server that you select.

///

/// note | Technical Details

The `servers` property in the OpenAPI specification is optional.

If you don't specify the `servers` parameter and `root_path` is equal to `/`, the `servers` property in the generated OpenAPI schema will be omitted entirely by default, which is the equivalent of a single server with a `url` value of `/`.

///
````

</details>

<details><summary><code>advanced/settings.md#the-config-file</code></summary>

```text
## The config file

Coming from the previous example, your `config.py` file could look like:


Notice that now we don't create a default instance `settings = Settings()`.
```

</details>

<details><summary><code>advanced/settings.md#read-settings-from-env</code></summary>

```text
## Read settings from `.env`

And then update your `config.py` with:


/// tip

The `model_config` attribute is used just for Pydantic configuration. You can read more at [Pydantic: Concepts: Configuration](https://pydantic.dev/docs/validation/latest/concepts/config/).

///

Here we define the config `env_file` inside of your Pydantic `Settings` class, and set the value to the filename with the dotenv file we want to use.
```

</details>

<details><summary><code>advanced/settings.md#use-the-settings</code></summary>

```text
## Use the `settings`

Then you can use the new `settings` object in your application:
```

</details>

<details><summary><code>deployment/concepts.md#in-a-remote-server</code></summary>

```text
## In a Remote Server

When you set up a remote server (a cloud server, a virtual machine, etc.) the simplest thing you can do is use `fastapi run` (which uses Uvicorn) or something  similar, manually, the same way you do when developing locally.

And it will work and will be useful **during development**.

But if your connection to the server is lost, the **running process** will probably die.

And if the server is restarted (for example after updates, or migrations from the cloud provider) you probably **won't notice it**. And because of that, you won't even know that you have to restart the process manually. So, your API will just stay dead. 😱
```

</details>

<details><summary><code>deployment/manually.md#server-machine-and-server-program</code></summary>

```text
## Server Machine and Server Program

There's a small detail about names to keep in mind. 💡

The word "**server**" is commonly used to refer to both the remote/cloud computer (the physical or virtual machine) and also the program that is running on that machine (e.g. Uvicorn).

Just keep in mind that when you read "server" in general, it could refer to one of those two things.

When referring to the remote machine, it's common to call it **server**, but also **machine**, **VM** (virtual machine), **node**. Those all refer to some type of remote machine, normally running Linux, where you run programs.
```

</details>

---

## unans-0020

- **type:** unanswerable  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** Can I use an event bus such as Redis Pub/Sub in FastAPI to publish and subscribe to events?

**Expected answer:** The FastAPI documentation does not cover this.

**Corpus check:** blind judge score 1 of 5 that the docs answer it (raw 1); verdict: not answered. Judge's reason: The passages discuss newsletters, sponsors, author contact, FastAPI Cloud, Server-Sent Events (SSE), and sub-applications. None of the passages mention event buses like Redis Pub/Sub or how to implement them in FastAPI.

Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):

<details><summary><code>help-fastapi.md#subscribe-to-the-newsletter</code></summary>

```text
## Subscribe to the newsletter

You can subscribe to the (infrequent) [**FastAPI and friends** newsletter](newsletter.md) to stay updated about:

* News about FastAPI and friends 🚀
* Guides 📝
* Features ✨
* Breaking changes 🚨
* Tips and tricks ✅
```

</details>

<details><summary><code>deployment/cloud.md#cloud-providers-sponsors</code></summary>

```text
## Cloud Providers - Sponsors

Some other cloud providers ✨ [**sponsor FastAPI**](https://github.com/sponsors/tiangolo) ✨ too. 🙇

You might also want to consider them to follow their guides and try their services:

* [Railway](https://docs.railway.com/guides/fastapi?utm_medium=integration&utm_source=docs&utm_campaign=fastapi)
```

</details>

<details><summary><code>help-fastapi.md#follow-the-author</code></summary>

```text
## Follow the author

You can follow [me (Sebastián Ramírez / `tiangolo`)](https://tiangolo.com), the author in a few places, to hear when I have news to share about FastAPI and friends:

* [@tiangolo on **GitHub**](https://github.com/tiangolo).
* [@tiangolo on **X (Twitter)**](https://x.com/tiangolo)
* [@tiangolo.com on **Bluesky**](https://bsky.app/profile/tiangolo.com)
* [@tiangolo on **LinkedIn**](https://www.linkedin.com/in/tiangolo/).
```

</details>

<details><summary><code>help-fastapi.md#try-fastapi-cloud</code></summary>

```text
## Try FastAPI Cloud

The main funding for FastAPI and friends comes from [**FastAPI Cloud**](https://fastapicloud.com), a platform to deploy FastAPI applications in a simple and fast way, with a single command, `fastapi deploy`.

FastAPI Cloud is built by the same team behind FastAPI. You can try it and consider it for your projects.
```

</details>

<details><summary><code>tutorial/stream-json-lines.md#server-sent-events-sse</code></summary>

```text
## Server-Sent Events (SSE)

FastAPI also has first-class support for Server-Sent Events (SSE), which are quite similar but with a couple of extra details. You can learn about them in the next chapter: [Server-Sent Events (SSE)](server-sent-events.md). 🤓
```

</details>

<details><summary><code>advanced/events.md#sub-applications</code></summary>

```text
## Sub Applications

🚨 Keep in mind that these lifespan events (startup and shutdown) will only be executed for the main application, not for [Sub Applications - Mounts](sub-applications.md).
```

</details>

<details><summary><code>advanced/sub-applications.md#sub-application</code></summary>

```text
## Sub-application

Then, create your sub-application, and its *path operations*.

This sub-application is just another standard FastAPI application, but this is the one that will be "mounted":
```

</details>

<details><summary><code>reference/sse.md#server-sent-events-eventsourceresponse-and-serversentevent</code></summary>

````text
## Server-Sent Events - `EventSourceResponse` and `ServerSentEvent`

To stream Server-Sent Events (SSE), use `yield` in your *path operation function* and set `response_class=EventSourceResponse`.

If you need to set SSE fields like `event`, `id`, `retry`, or `comment`, you can `yield` `ServerSentEvent` objects instead of plain data.

Read more about it in the [FastAPI docs for Server-Sent Events (SSE)](https://fastapi.tiangolo.com/tutorial/server-sent-events/).

You can import them directly from `fastapi.sse`:

```python
from fastapi.sse import EventSourceResponse, ServerSentEvent
```
````

</details>

---

## unans-0026

- **type:** unanswerable  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 3

**Question:** What are the best practices for implementing multi-tenant routing in FastAPI using its built-in multi-tenant features?

**Expected answer:** The FastAPI documentation does not cover this.

**Corpus check:** blind judge score 1 of 5 that the docs answer it (raw 1); verdict: not answered. Judge's reason: The question asks for best practices for implementing multi-tenant routing using FastAPI's built-in multi-tenant features. The passages discuss Docker deployment, including routers, and mention using `--workers` for multi-process execution, but they do not discuss or explain any 'multi-tenant routing' features within FastAPI. Therefore, the passages do not answer the question.

Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):

<details><summary><code>deployment/docker.md#fastapi-in-containers-docker</code></summary>

````text
## FastAPI in Containers - Docker

When deploying FastAPI applications a common approach is to build a **Linux container image**. It's normally done using [**Docker**](https://www.docker.com/). You can then deploy that container image in one of a few possible ways.

Using Linux containers has several advantages including **security**, **replicability**, **simplicity**, and others.

/// tip

In a hurry and already know this stuff? Jump to the [`Dockerfile` below 👇](#build-a-docker-image-for-fastapi).

///

<details>
<summary>Dockerfile Preview 👀</summary>

```Dockerfile
FROM python:3.14

WORKDIR /code

COPY ./requirements.txt /code/requirements.txt

RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

COPY ./app /code/app

CMD ["fastapi", "run", "app/main.py", "--port", "80"]

# If running behind a proxy like Nginx or Traefik add --proxy-headers
# CMD ["fastapi", "run", "app/main.py", "--port", "80", "--proxy-headers"]
```

</details>
````

</details>

<details><summary><code>advanced/openapi-callbacks.md#add-the-callback-router</code></summary>

```text
## Add the callback router

At this point you have the *callback path operation(s)* needed (the one(s) that the *external developer*  should implement in the *external API*) in the callback router you created above.

Now use the parameter `callbacks` in *your API's path operation decorator* to pass the attribute `.routes` from that callback router:


/// tip

Notice that you are not passing the router itself (`invoices_callback_router`) to `callbacks=`, but its `.routes`, as in `invoices_callback_router.routes`. FastAPI will use those routes to generate the callback OpenAPI documentation.

///
```

</details>

<details><summary><code>tutorial/bigger-applications.md#include-the-apirouters-for-users-and-items</code></summary>

```text
## Include the `APIRouter`s for `users` and `items`

Now, let's include the `router`s from the submodules `users` and `items`:


/// note

`users.router` contains the `APIRouter` inside of the file `app/routers/users.py`.

And `items.router` contains the `APIRouter` inside of the file `app/routers/items.py`.

///

With `app.include_router()` we can add each `APIRouter` to the main `FastAPI` application.

It will include all the routes from that router as part of it.

/// note | Technical Details

FastAPI keeps the original `APIRouter` and its `APIRoute`s active when the router is included in the main application.

That means custom `APIRouter` and `APIRoute` subclasses can still participate after the router is included.

///

/// tip

You don't have to worry about performance when including routers.

This is designed to be lightweight and to avoid adding overhead to each request.

So it won't affect performance. ⚡

///
```

</details>

<details><summary><code>tutorial/bigger-applications.md#include-a-path-operation</code></summary>

```text
## Include a *path operation*

We can also add *path operations* directly to the `FastAPI` app.

Here we do it... just to show that we can 🤷:


and it will work correctly, together with all the other *path operations* added with `app.include_router()`.

/// note | Very Technical Details

**Note**: this is a very technical detail that you probably can **just skip**.

---

The `APIRouter`s are not "mounted", they are not isolated from the rest of the application.

This is because we want to include their *path operations* in the OpenAPI schema and the user interfaces.

FastAPI keeps the original routers and path operations active, and combines the router prefixes, dependencies, tags, responses, and other metadata when handling requests and generating OpenAPI.

///
```

</details>

<details><summary><code>deployment/fastapicloud.md#deploy-your-own-server</code></summary>

```text
## Deploy your own server

I will also teach you later in this **Deployment** guide all the details, so you can understand what is going on, what needs to happen, or how to deploy FastAPI apps on your own, also with your own servers. 🤓
```

</details>

<details><summary><code>features.md#features</code></summary>

```text
## Features


```

</details>

<details><summary><code>alternatives.md#uvicorn</code></summary>

```text
## [Uvicorn](https://uvicorn.dev)

Uvicorn is a lightning-fast ASGI server, built on uvloop and httptools.

It is not a web framework, but a server. For example, it doesn't provide tools for routing by paths. That's something that a framework like Starlette (or **FastAPI**) would provide on top.

It is the recommended server for Starlette and **FastAPI**.

/// tip | **FastAPI** recommends it as

The main web server to run **FastAPI** applications.

You can also use the `--workers` command line option to have an asynchronous multi-process server.

Check more details in the [Deployment](deployment/index.md) section.

///
```

</details>

<details><summary><code>alternatives.md#intro</code></summary>

```text
## Intro

**FastAPI** wouldn't exist if not for the previous work of others.

There have been many tools created before that have helped inspire its creation.

I have been avoiding the creation of a new framework for several years. First I tried to solve all the features covered by **FastAPI** using many different frameworks, plug-ins, and tools.

But at some point, there was no other option than creating something that provided all these features, taking the best ideas from previous tools, and combining them in the best way possible, using language features that weren't even available before (Python 3.6+ type hints).
```

</details>

<details><summary><code>features.md#fastapi-features</code></summary>

```text
## FastAPI features

**FastAPI** gives you the following:
```

</details>

<details><summary><code>deployment/server-workers.md#recap</code></summary>

```text
## Recap

You can use multiple worker processes with the `--workers` CLI option with the `fastapi` or `uvicorn` commands to take advantage of **multi-core CPUs**, to run **multiple processes in parallel**.

You could use these tools and ideas if you are setting up **your own deployment system** while taking care of the other deployment concepts yourself.

Check out the next chapter to learn about **FastAPI** with containers (e.g. Docker and Kubernetes). You will see that those tools have simple ways to solve the other **deployment concepts** as well. ✨
```

</details>

---

## unans-0032

- **type:** unanswerable  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 4

**Question:** What are the best practices for using Google Cloud Storage with FastAPI applications?

**Expected answer:** The FastAPI documentation does not cover this.

**Corpus check:** blind judge score 1 of 5 that the docs answer it (raw 1); verdict: not answered. Judge's reason: The passages only state that you can deploy FastAPI to any cloud provider and refer the user to the provider's guides. They do not provide any specific information or best practices for integrating Google Cloud Storage with FastAPI applications.

Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):

<details><summary><code>tutorial/first-steps.md#deploy-to-other-cloud-providers</code></summary>

```text
## Deploy to other cloud providers

FastAPI is open source and based on standards. You can deploy FastAPI apps to any cloud provider you choose.

Follow your cloud provider's guides to deploy FastAPI apps with them. 🤓
```

</details>

<details><summary><code>index.md#deploy-to-other-cloud-providers</code></summary>

```text
## Deploy to other cloud providers

FastAPI is open source and based on standards. You can deploy FastAPI apps to any cloud provider you choose.

Follow your cloud provider's guides to deploy FastAPI apps with them. 🤓
```

</details>

<details><summary><code>deployment/fastapicloud.md#deploy-to-other-cloud-providers</code></summary>

```text
## Deploy to other cloud providers

FastAPI is open source and based on standards. You can deploy FastAPI apps to any cloud provider you choose.

Follow your cloud provider's guides to deploy FastAPI apps with them. 🤓
```

</details>

<details><summary><code>deployment/fastapicloud.md#about-fastapi-cloud</code></summary>

```text
## About FastAPI Cloud

**[FastAPI Cloud](https://fastapicloud.com)** is built by the same author and team behind **FastAPI**.

It streamlines the process of **building**, **deploying**, and **accessing** an API with minimal effort.

It brings the same **developer experience** of building apps with FastAPI to **deploying** them to the cloud. 🎉

It will also take care of most of the things you would need when deploying an app, like:

* HTTPS
* Replication, with autoscaling based on requests
* etc.

FastAPI Cloud is the primary sponsor and funding provider for the *FastAPI and friends* open source projects. ✨
```

</details>

<details><summary><code>deployment/cloud.md#fastapi-cloud</code></summary>

```text
## FastAPI Cloud

**[FastAPI Cloud](https://fastapicloud.com)** is built by the same author and team behind **FastAPI**.

It streamlines the process of **building**, **deploying**, and **accessing** an API with minimal effort.

It brings the same **developer experience** of building apps with FastAPI to **deploying** them to the cloud. 🎉

FastAPI Cloud is the primary sponsor and funding provider for the *FastAPI and friends* open source projects. ✨
```

</details>

<details><summary><code>help-fastapi.md#try-fastapi-cloud</code></summary>

```text
## Try FastAPI Cloud

The main funding for FastAPI and friends comes from [**FastAPI Cloud**](https://fastapicloud.com), a platform to deploy FastAPI applications in a simple and fast way, with a single command, `fastapi deploy`.

FastAPI Cloud is built by the same team behind FastAPI. You can try it and consider it for your projects.
```

</details>

<details><summary><code>index.md#without-fastapi-cloud-cli</code></summary>

```text
## Without `fastapi-cloud-cli`

If you want to install FastAPI with the standard dependencies but without the `fastapi-cloud-cli`, you can install with `uv add "fastapi[standard-no-fastapi-cloud-cli]"`.
```

</details>

<details><summary><code>deployment/cloud.md#deploy-fastapi-on-cloud-providers</code></summary>

```text
## Deploy FastAPI on Cloud Providers

You can use virtually **any cloud provider** to deploy your FastAPI application.

In most of the cases, the main cloud providers have guides to deploy FastAPI with them.
```

</details>

---

## unans-0033

- **type:** unanswerable  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** Como posso configurar o armazenamento em nuvem integrado no FastAPI para salvar arquivos de upload?

**Expected answer:** A documentação do FastAPI não cobre isso.

**Corpus check:** blind judge score 1 of 5 that the docs answer it (raw 1); verdict: not answered. Judge's reason: The question asks how to configure *integrated* cloud storage for saving uploaded files. The passages discuss deploying to cloud providers (FastAPI Cloud, other providers) and handling file uploads (using UploadFile, body limits), but they do not provide any information or procedure on how to configure *integrated* cloud storage (like S3, Google Cloud Storage, etc.) within FastAPI itself. The closest information is about file handling, not external storage integration.

Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):

<details><summary><code>tutorial/first-steps.md#deploy-your-app-optional</code></summary>

````text
## Deploy your app (optional)

You can optionally deploy your FastAPI app to [FastAPI Cloud](https://fastapicloud.com) with a single command. 🚀

<div class="termy">

```console
$ uv run fastapi deploy

Deploying to FastAPI Cloud...

✅ Deployment successful!

🐔 Ready the chicken! Your app is ready at https://myapp.fastapicloud.dev
```

</div>

The CLI will automatically detect your FastAPI application and deploy it to the cloud. If you are not logged in, your browser will open to complete the authentication process.

That's it! Now you can access your app at that URL. ✨
````

</details>

<details><summary><code>index.md#deploy-your-app-optional</code></summary>

````text
## Deploy your app (optional)

You can optionally deploy your FastAPI app to [FastAPI Cloud](https://fastapicloud.com) with a single command. 🚀

<div class="termy">

```console
$ uv run fastapi deploy

Deploying to FastAPI Cloud...

✅ Deployment successful!

🐔 Ready the chicken! Your app is ready at https://myapp.fastapicloud.dev
```

</div>

The CLI will automatically detect your FastAPI application and deploy it to the cloud. If you are not logged in, your browser will open to complete the authentication process.

That's it! Now you can access your app at that URL. ✨
````

</details>

<details><summary><code>tutorial/first-steps.md#deploy-to-other-cloud-providers</code></summary>

```text
## Deploy to other cloud providers

FastAPI is open source and based on standards. You can deploy FastAPI apps to any cloud provider you choose.

Follow your cloud provider's guides to deploy FastAPI apps with them. 🤓
```

</details>

<details><summary><code>deployment/fastapicloud.md#deploy-to-other-cloud-providers</code></summary>

```text
## Deploy to other cloud providers

FastAPI is open source and based on standards. You can deploy FastAPI apps to any cloud provider you choose.

Follow your cloud provider's guides to deploy FastAPI apps with them. 🤓
```

</details>

<details><summary><code>index.md#deploy-to-other-cloud-providers</code></summary>

```text
## Deploy to other cloud providers

FastAPI is open source and based on standards. You can deploy FastAPI apps to any cloud provider you choose.

Follow your cloud provider's guides to deploy FastAPI apps with them. 🤓
```

</details>

<details><summary><code>tutorial/request-files.md#optional-file-upload</code></summary>

```text
## Optional File Upload

You can make a file optional by using standard type annotations and setting a default value of `None`:
```

</details>

<details><summary><code>index.md#check-it</code></summary>

````text
## Check it

Open your browser at [http://127.0.0.1:8000/items/5?q=somequery](http://127.0.0.1:8000/items/5?q=somequery).

You will see the JSON response as:

```JSON
{"item_id": 5, "q": "somequery"}
```

You already created an API that:

* Receives HTTP requests in the _paths_ `/` and `/items/{item_id}`.
* Both _paths_ take `GET` <em>operations</em> (also known as HTTP _methods_).
* The _path_ `/items/{item_id}` has a _path parameter_ `item_id` that should be an `int`.
* The _path_ `/items/{item_id}` has an optional `str` _query parameter_ `q`.
````

</details>

<details><summary><code>advanced/request-body-limits.md#what-counts-toward-the-limit</code></summary>

```text
## What counts toward the limit?

The limit applies to the **whole request body**. If you upload two files in the same request, both files, any form fields, and the bytes used to encode the multipart form all count toward that one limit. The URL and request headers are outside the body.

**FastAPI** counts the bytes it reads, even if the client sends the body in chunks without a `Content-Length` header. If a read exceeds the limit, FastAPI stops reading and returns an HTTP **413 Content Too Large** response if the response hasn't started yet.

If your *path operation* reads the body itself, it can start running before FastAPI knows the total size. For example, if you're streaming an upload to a temporary file, finish reading it before you publish the file.

With [`UploadFile`](../tutorial/request-files.md#file-parameters-with-uploadfile), a file can move from memory to disk as it grows. Its contents still count toward the same limit.
```

</details>

<details><summary><code>tutorial/request-files.md#multiple-file-uploads</code></summary>

```text
## Multiple File Uploads

It's possible to upload several files at the same time.

They would be associated to the same "form field" sent using "form data".

To use that, declare a list of `bytes` or `UploadFile`:


You will receive, as declared, a `list` of `bytes` or `UploadFile`s.

/// note | Technical Details

You could also use `from starlette.responses import HTMLResponse`.

**FastAPI** provides the same `starlette.responses` as `fastapi.responses` just as a convenience for you, the developer. But most of the available responses come directly from Starlette.

///
```

</details>

<details><summary><code>advanced/request-body-limits.md#request-body-limits</code></summary>

```text
## Request Body Limits

Imagine your app receives small JSON requests, but you also want to let users upload larger files.

You can set `max_body_size` in bytes when you create your `FastAPI` app. Then you can set a different limit for an `APIRouter` or for a single *path operation*.


* `POST /items` uses the app's limit of 1 MiB (`1024 * 1024` bytes).
* `POST /uploads/` uses the router's limit of 100 MiB.
* `POST /uploads/small` has its own limit of 10 MiB.
```

</details>

---

## unans-0042

- **type:** unanswerable  
- **language:** pt  
- **filter scores:** grounded 5, self_contained 5, realistic 4

**Question:** Como habilito uma bandeira de recurso específica em tempo de execução no FastAPI?

**Expected answer:** A documentação do FastAPI não cobre isso.

**Corpus check:** blind judge score 1 of 5 that the docs answer it (raw 1); verdict: not answered. Judge's reason: The question asks how to enable a specific resource flag at runtime in FastAPI. The provided passages discuss using `Response` parameters for status codes/headers, dependencies with `yield`, custom ID generation, and callbacks, but none of these directly address how to enable a 'resource flag' at runtime in the way the question implies (e.g., a feature flag or a specific configuration flag for a resource).

*   **Grounded:** The passages do not contain information on enabling a specific resource flag at runtime.
*   **Self-contained:** The question is clear on its own.
*   **Realistic:** A developer might ask this, but the provided context doesn't support the answer.

Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):

<details><summary><code>alternatives.md#used-by-fastapi</code></summary>

```text
## Used by **FastAPI**


```

</details>

<details><summary><code>advanced/response-change-status-code.md#use-a-response-parameter</code></summary>

```text
## Use a `Response` parameter

You can declare a parameter of type `Response` in your *path operation function* (as you can do for cookies and headers).

And then you can set the `status_code` in that *temporary* response object.


And then you can return any object you need, as you normally would (a `dict`, a database model, etc).

And if you declared a `response_model`, it will still be used to filter and convert the object you returned.

**FastAPI** will use that *temporary* response to extract the status code (also cookies and headers), and will put them in the final response that contains the value you returned, filtered by any `response_model`.

You can also declare the `Response` parameter in dependencies, and set the status code in them. But keep in mind that the last one to be set will win.
```

</details>

<details><summary><code>tutorial/dependencies/dependencies-with-yield.md#dependencies-with-yield</code></summary>

```text
## Dependencies with yield

FastAPI supports dependencies that do some <dfn title='sometimes also called "exit code", "cleanup code", "teardown code", "closing code", "context manager exit code", etc.'>extra steps after finishing</dfn>.

To do this, use `yield` instead of `return`, and write the extra steps (code) after.

/// tip

Make sure to use `yield` one single time per dependency.

///

/// note | Technical Details

Any function that is valid to use with:

* [`@contextlib.contextmanager`](https://docs.python.org/3/library/contextlib.html#contextlib.contextmanager) or
* [`@contextlib.asynccontextmanager`](https://docs.python.org/3/library/contextlib.html#contextlib.asynccontextmanager)

would be valid to use as a **FastAPI** dependency.

In fact, FastAPI uses those two decorators internally.

///
```

</details>

<details><summary><code>advanced/generate-clients.md#custom-generate-unique-id-function</code></summary>

```text
## Custom Generate Unique ID Function

FastAPI uses a **unique ID** for each *path operation*, which is used for the **operation ID** and also for the names of any needed custom models, for requests or responses.

You can customize that function. It takes an `APIRoute` and outputs a string.

For example, here it is using the first tag (you will probably have only one tag) and the *path operation* name (the function name).

You can then pass that custom function to **FastAPI** as the `generate_unique_id_function` parameter:
```

</details>

<details><summary><code>advanced/openapi-callbacks.md#add-the-callback-router</code></summary>

```text
## Add the callback router

At this point you have the *callback path operation(s)* needed (the one(s) that the *external developer*  should implement in the *external API*) in the callback router you created above.

Now use the parameter `callbacks` in *your API's path operation decorator* to pass the attribute `.routes` from that callback router:


/// tip

Notice that you are not passing the router itself (`invoices_callback_router`) to `callbacks=`, but its `.routes`, as in `invoices_callback_router.routes`. FastAPI will use those routes to generate the callback OpenAPI documentation.

///
```

</details>

<details><summary><code>index.md#check-it</code></summary>

````text
## Check it

Open your browser at [http://127.0.0.1:8000/items/5?q=somequery](http://127.0.0.1:8000/items/5?q=somequery).

You will see the JSON response as:

```JSON
{"item_id": 5, "q": "somequery"}
```

You already created an API that:

* Receives HTTP requests in the _paths_ `/` and `/items/{item_id}`.
* Both _paths_ take `GET` <em>operations</em> (also known as HTTP _methods_).
* The _path_ `/items/{item_id}` has a _path parameter_ `item_id` that should be an `int`.
* The _path_ `/items/{item_id}` has an optional `str` _query parameter_ `q`.
````

</details>

<details><summary><code>index.md#fastapi</code></summary>

```text
## FastAPI

<style>
.md-content .md-typeset h1 { display: none; }
</style>

<p align="center">
  <a href="https://fastapi.tiangolo.com"><img src="https://fastapi.tiangolo.com/img/logo-margin/logo-teal.png" alt="FastAPI"></a>
</p>
<p align="center">
    <em>FastAPI framework, high performance, easy to learn, fast to code, ready for production</em>
</p>
<p align="center">
<a href="https://github.com/fastapi/fastapi/actions?query=workflow%3ATest+event%3Apush+branch%3Amaster">
    <img src="https://github.com/fastapi/fastapi/actions/workflows/test.yml/badge.svg?event=push&branch=master" alt="Test">
</a>
<a href="https://coverage-badge.samuelcolvin.workers.dev/redirect/fastapi/fastapi">
    <img src="https://coverage-badge.samuelcolvin.workers.dev/fastapi/fastapi.svg" alt="Coverage">
</a>
<a href="https://pypi.org/project/fastapi">
    <img src="https://img.shields.io/pypi/v/fastapi?color=%2334D058&label=pypi%20package" alt="Package version">
</a>
<a href="https://pypi.org/project/fastapi">
    <img src="https://img.shields.io/pypi/pyversions/fastapi.svg?color=%2334D058" alt="Supported Python versions">
</a>
</p>

---

**Documentation**: [https://fastapi.tiangolo.com](https://fastapi.tiangolo.com)

**Source Code**: [https://github.com/fastapi/fastapi](https://github.com/fastapi/fastapi)

---

FastAPI is a modern, fast (high-performance), web framework for building APIs with Python based on standard Python type hints.

<!-- agent-banner -->

The key features are:

* **Fast**: Very high performance, on par with **NodeJS** and **Go** (thanks to Starlette and Pydantic). [One of the fastest Python frameworks available](#performance).
* **Fast to code**: Increase the speed to develop features by about 200% to 300%. *
* **Fewer bugs**: Reduce about 40% of human (developer) induced errors. *
* **Intuitive**: Great editor support. <dfn title="also known as auto-complete, autocompletion, IntelliSense">Completion</dfn> everywhere. Less time debugging.
* **Easy**: Designed to be easy to use and learn. Less time reading docs.
* **Short**: Minimize code duplication. Multiple features from each parameter declaration. Fewer bugs.
* **Robust**: Get production-ready code. With automatic interactive documentation.
* **Standards-based**: Based on (and fully compatible with) the open standards for APIs: [OpenAPI](https://github.com/OAI/OpenAPI-Specification) (previously known as Swagger) and [JSON Schema](https://json-schema.org/).

<small>* estimation based on tests conducted by an internal development team, building production applications.</small>
```

</details>

<details><summary><code>index.md#opinions</code></summary>

```text
## Opinions

<!-- only-mkdocs -->
<div class="fastapi-opinions" data-fastapi-opinions>
  <div class="fastapi-opinions__tabs" role="tablist" aria-label="Companies using FastAPI">
    <button class="fastapi-opinions__tab" role="tab" type="button" id="fo-tab-microsoft" aria-controls="fo-panel-microsoft" aria-selected="true" tabindex="0">
      <span class="fastapi-opinions__mark"><img src="/img/logos/microsoft.svg" alt="Microsoft" loading="lazy"></span>
    </button>
    <button class="fastapi-opinions__tab" role="tab" type="button" id="fo-tab-uber" aria-controls="fo-panel-uber" aria-selected="false" tabindex="-1">
      <span class="fastapi-opinions__mark"><img src="/img/logos/uber.svg" alt="Uber" loading="lazy"></span>
    </button>
    <button class="fastapi-opinions__tab" role="tab" type="button" id="fo-tab-netflix" aria-controls="fo-panel-netflix" aria-selected="false" tabindex="-1">
      <span class="fastapi-opinions__mark"><img src="/img/logos/netflix.svg" alt="Netflix" loading="lazy"></span>
    </button>
    <button class="fastapi-opinions__tab" role="tab" type="button" id="fo-tab-cisco" aria-controls="fo-panel-cisco" aria-selected="false" tabindex="-1">
      <span class="fastapi-opinions__mark"><img src="/img/logos/cisco.svg" alt="Cisco" loading="lazy"></span>
    </button>
  </div>

  <div class="fastapi-opinions__panel" id="fo-panel-microsoft" role="tabpanel" aria-labelledby="fo-tab-microsoft" tabindex="0">
    <blockquote class="fastapi-opinions__quote">"I'm using <strong>FastAPI</strong> a ton these days. I'm actually planning to use it for all of my team's <strong>ML services at Microsoft</strong>. Some of them are getting integrated into the core <strong>Windows</strong> product and some <strong>Office</strong> products."</blockquote>
    <div class="fastapi-opinions__attr">— Kabir Khan, <strong>Microsoft</strong> <a href="https://github.com/fastapi/fastapi/pull/26">(ref)</a></div>
  </div>
  <div class="fastapi-opinions__panel" id="fo-panel-uber" role="tabpanel" aria-labelledby="fo-tab-uber" tabindex="0" hidden>
    <blockquote class="fastapi-opinions__quote">"We adopted the <strong>FastAPI</strong> library to spawn a <strong>REST</strong> server that can be queried to obtain <strong>predictions</strong>." <em>[for Ludwig]</em></blockquote>
    <div class="fastapi-opinions__attr">— Piero Molino, Yaroslav Dudin, Sai Sumanth Miryala, <strong>Uber</strong> <a href="https://www.uber.com/us/en/blog/ludwig-v0-2/">(ref)</a></div>
  </div>
  <div class="fastapi-opinions__panel" id="fo-panel-netflix" role="tabpanel" aria-labelledby="fo-tab-netflix" tabindex="0" hidden>
    <blockquote class="fastapi-opinions__quote">"<strong>Netflix</strong> is pleased to announce the open-source release of our <strong>crisis management</strong> orchestration framework: <strong>Dispatch</strong>!" <em>[built with FastAPI]</em></blockquote>
    <div class="fastapi-opinions__attr">— Kevin Glisson, Marc Vilanova, Forest Monsen, <strong>Netflix</strong> <a href="https://netflixtechblog.com/introducing-dispatch-da4b8a2a8072">(ref)</a></div>
  </div>
  <div class="fastapi-opinions__panel" id="fo-panel-cisco" role="tabpanel" aria-labelledby="fo-tab-cisco" tabindex="0" hidden>
    <blockquote class="fastapi-opinions__quote">"If anyone is looking to build a production Python API, I would highly recommend <strong>FastAPI</strong>. It is <strong>beautifully designed</strong>, <strong>simple to use</strong> and <strong>highly scalable</strong> — it has become a <strong>key component</strong> in our API-first development strategy."</blockquote>
    <div class="fastapi-opinions__attr">— Deon Pillsbury, <strong>Cisco</strong> <a href="https://www.linkedin.com/posts/deonpillsbury_cisco-cx-python-activity-6963242628536487936-trAp/">(ref)</a></div>
  </div>
</div>
<!-- /only-mkdocs -->

<div class="only-github" markdown="1">

"_[...] I'm using **FastAPI** a ton these days. [...] I'm actually planning to use it for all of my team's **ML services at Microsoft**. Some of them are getting integrated into the core **Windows** product and some **Office** products._"

<div style="text-align: right; margin-right: 10%;">Kabir Khan - <strong>Microsoft</strong> <a href="https://github.com/fastapi/fastapi/pull/26"><small>(ref)</small></a></div>

---

"_We adopted the **FastAPI** library to spawn a **REST** server that can be queried to obtain **predictions**. [for Ludwig]_"

<div style="text-align: right; margin-right: 10%;">Piero Molino, Yaroslav Dudin, and Sai Sumanth Miryala - <strong>Uber</strong> <a href="https://www.uber.com/us/en/blog/ludwig-v0-2/"><small>(ref)</small></a></div>

---

"_**Netflix** is pleased to announce the open-source release of our **crisis management** orchestration framework: **Dispatch**! [built with **FastAPI**]_"

<div style="text-align: right; margin-right: 10%;">Kevin Glisson, Marc Vilanova, Forest Monsen - <strong>Netflix</strong> <a href="https://netflixtechblog.com/introducing-dispatch-da4b8a2a8072"><small>(ref)</small></a></div>

---

"_If anyone is looking to build a production Python API, I would highly recommend **FastAPI**. It is **beautifully designed**, **simple to use** and **highly scalable**, it has become a **key component** in our API first development strategy and is driving many automations and services such as our Virtual TAC Engineer._"

<div style="text-align: right; margin-right: 10%;">Deon Pillsbury - <strong>Cisco</strong> <a href="https://www.linkedin.com/posts/deonpillsbury_cisco-cx-python-activity-6963242628536487936-trAp/"><small>(ref)</small></a></div>

---

</div>
```

</details>

<details><summary><code>how-to/extending-openapi.md#normal-fastapi</code></summary>

```text
## Normal **FastAPI**

First, write all your **FastAPI** application as normally:
```

</details>

---

## unans-0050

- **type:** unanswerable  
- **language:** en  
- **filter scores:** grounded 5, self_contained 5, realistic 5

**Question:** Can I integrate spreadsheet generation like Excel files into a FastAPI application?

**Expected answer:** The FastAPI documentation does not cover this.

**Corpus check:** blind judge score 1 of 5 that the docs answer it (raw 1); verdict: not answered. Judge's reason: The passages discuss GraphQL, Dependency Injection, Static Files, and OAuth2 security, but they do not mention or provide any information on how to integrate spreadsheet generation (like Excel files) into a FastAPI application. Therefore, the question is not grounded in the provided text.

Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):

<details><summary><code>how-to/graphql.md#graphql</code></summary>

```text
## GraphQL

As **FastAPI** is based on the **ASGI** standard, it's very easy to integrate any **GraphQL** library also compatible with ASGI.

You can combine normal FastAPI *path operations* with GraphQL on the same application.

/// tip

**GraphQL** solves some very specific use cases.

It has **advantages** and **disadvantages** when compared to common **web APIs**.

Make sure you evaluate if the **benefits** for your use case compensate the **drawbacks**. 🤓

///
```

</details>

<details><summary><code>features.md#dependency-injection</code></summary>

```text
## Dependency Injection

FastAPI includes an extremely easy to use, but extremely powerful <dfn title='also known as "components", "resources", "services", "providers"'><strong>Dependency Injection</strong></dfn> system.

* Even dependencies can have dependencies, creating a hierarchy or **"graph" of dependencies**.
* All **automatically handled** by the framework.
* All the dependencies can require data from requests and **augment the path operation** constraints and automatic documentation.
* **Automatic validation** even for *path operation* parameters defined in dependencies.
* Support for complex user authentication systems, **database connections**, etc.
* **No compromise** with databases, frontends, etc. But easy integration with all of them.
```

</details>

<details><summary><code>alternatives.md#used-by-fastapi</code></summary>

```text
## Used by **FastAPI**


```

</details>

<details><summary><code>how-to/graphql.md#graphql-with-strawberry</code></summary>

```text
## GraphQL with Strawberry

If you need or want to work with **GraphQL**, [**Strawberry**](https://strawberry.rocks/) is the **recommended** library as it has the design closest to **FastAPI's** design, it's all based on **type annotations**.

Depending on your use case, you might prefer to use a different library, but if you asked me, I would probably suggest you try **Strawberry**.

Here's a small preview of how you could integrate Strawberry with FastAPI:


You can learn more about Strawberry in the [Strawberry documentation](https://strawberry.rocks/).

And also the docs about [Strawberry with FastAPI](https://strawberry.rocks/docs/integrations/fastapi).
```

</details>

<details><summary><code>index.md#opinions</code></summary>

```text
## Opinions

<!-- only-mkdocs -->
<div class="fastapi-opinions" data-fastapi-opinions>
  <div class="fastapi-opinions__tabs" role="tablist" aria-label="Companies using FastAPI">
    <button class="fastapi-opinions__tab" role="tab" type="button" id="fo-tab-microsoft" aria-controls="fo-panel-microsoft" aria-selected="true" tabindex="0">
      <span class="fastapi-opinions__mark"><img src="/img/logos/microsoft.svg" alt="Microsoft" loading="lazy"></span>
    </button>
    <button class="fastapi-opinions__tab" role="tab" type="button" id="fo-tab-uber" aria-controls="fo-panel-uber" aria-selected="false" tabindex="-1">
      <span class="fastapi-opinions__mark"><img src="/img/logos/uber.svg" alt="Uber" loading="lazy"></span>
    </button>
    <button class="fastapi-opinions__tab" role="tab" type="button" id="fo-tab-netflix" aria-controls="fo-panel-netflix" aria-selected="false" tabindex="-1">
      <span class="fastapi-opinions__mark"><img src="/img/logos/netflix.svg" alt="Netflix" loading="lazy"></span>
    </button>
    <button class="fastapi-opinions__tab" role="tab" type="button" id="fo-tab-cisco" aria-controls="fo-panel-cisco" aria-selected="false" tabindex="-1">
      <span class="fastapi-opinions__mark"><img src="/img/logos/cisco.svg" alt="Cisco" loading="lazy"></span>
    </button>
  </div>

  <div class="fastapi-opinions__panel" id="fo-panel-microsoft" role="tabpanel" aria-labelledby="fo-tab-microsoft" tabindex="0">
    <blockquote class="fastapi-opinions__quote">"I'm using <strong>FastAPI</strong> a ton these days. I'm actually planning to use it for all of my team's <strong>ML services at Microsoft</strong>. Some of them are getting integrated into the core <strong>Windows</strong> product and some <strong>Office</strong> products."</blockquote>
    <div class="fastapi-opinions__attr">— Kabir Khan, <strong>Microsoft</strong> <a href="https://github.com/fastapi/fastapi/pull/26">(ref)</a></div>
  </div>
  <div class="fastapi-opinions__panel" id="fo-panel-uber" role="tabpanel" aria-labelledby="fo-tab-uber" tabindex="0" hidden>
    <blockquote class="fastapi-opinions__quote">"We adopted the <strong>FastAPI</strong> library to spawn a <strong>REST</strong> server that can be queried to obtain <strong>predictions</strong>." <em>[for Ludwig]</em></blockquote>
    <div class="fastapi-opinions__attr">— Piero Molino, Yaroslav Dudin, Sai Sumanth Miryala, <strong>Uber</strong> <a href="https://www.uber.com/us/en/blog/ludwig-v0-2/">(ref)</a></div>
  </div>
  <div class="fastapi-opinions__panel" id="fo-panel-netflix" role="tabpanel" aria-labelledby="fo-tab-netflix" tabindex="0" hidden>
    <blockquote class="fastapi-opinions__quote">"<strong>Netflix</strong> is pleased to announce the open-source release of our <strong>crisis management</strong> orchestration framework: <strong>Dispatch</strong>!" <em>[built with FastAPI]</em></blockquote>
    <div class="fastapi-opinions__attr">— Kevin Glisson, Marc Vilanova, Forest Monsen, <strong>Netflix</strong> <a href="https://netflixtechblog.com/introducing-dispatch-da4b8a2a8072">(ref)</a></div>
  </div>
  <div class="fastapi-opinions__panel" id="fo-panel-cisco" role="tabpanel" aria-labelledby="fo-tab-cisco" tabindex="0" hidden>
    <blockquote class="fastapi-opinions__quote">"If anyone is looking to build a production Python API, I would highly recommend <strong>FastAPI</strong>. It is <strong>beautifully designed</strong>, <strong>simple to use</strong> and <strong>highly scalable</strong> — it has become a <strong>key component</strong> in our API-first development strategy."</blockquote>
    <div class="fastapi-opinions__attr">— Deon Pillsbury, <strong>Cisco</strong> <a href="https://www.linkedin.com/posts/deonpillsbury_cisco-cx-python-activity-6963242628536487936-trAp/">(ref)</a></div>
  </div>
</div>
<!-- /only-mkdocs -->

<div class="only-github" markdown="1">

"_[...] I'm using **FastAPI** a ton these days. [...] I'm actually planning to use it for all of my team's **ML services at Microsoft**. Some of them are getting integrated into the core **Windows** product and some **Office** products._"

<div style="text-align: right; margin-right: 10%;">Kabir Khan - <strong>Microsoft</strong> <a href="https://github.com/fastapi/fastapi/pull/26"><small>(ref)</small></a></div>

---

"_We adopted the **FastAPI** library to spawn a **REST** server that can be queried to obtain **predictions**. [for Ludwig]_"

<div style="text-align: right; margin-right: 10%;">Piero Molino, Yaroslav Dudin, and Sai Sumanth Miryala - <strong>Uber</strong> <a href="https://www.uber.com/us/en/blog/ludwig-v0-2/"><small>(ref)</small></a></div>

---

"_**Netflix** is pleased to announce the open-source release of our **crisis management** orchestration framework: **Dispatch**! [built with **FastAPI**]_"

<div style="text-align: right; margin-right: 10%;">Kevin Glisson, Marc Vilanova, Forest Monsen - <strong>Netflix</strong> <a href="https://netflixtechblog.com/introducing-dispatch-da4b8a2a8072"><small>(ref)</small></a></div>

---

"_If anyone is looking to build a production Python API, I would highly recommend **FastAPI**. It is **beautifully designed**, **simple to use** and **highly scalable**, it has become a **key component** in our API first development strategy and is driving many automations and services such as our Virtual TAC Engineer._"

<div style="text-align: right; margin-right: 10%;">Deon Pillsbury - <strong>Cisco</strong> <a href="https://www.linkedin.com/posts/deonpillsbury_cisco-cx-python-activity-6963242628536487936-trAp/"><small>(ref)</small></a></div>

---

</div>
```

</details>

<details><summary><code>tutorial/response-model.md#disable-response-model</code></summary>

```text
## Disable Response Model

Continuing from the example above, you might not want to have the default data validation, documentation, filtering, etc. that is performed by FastAPI.

But you might want to still keep the return type annotation in the function to get the support from tools like editors and type checkers (e.g. mypy).

In this case, you can disable the response model generation by setting `response_model=None`:


This will make FastAPI skip the response model generation and that way you can have any return type annotations you need without it affecting your FastAPI application. 🤓
```

</details>

<details><summary><code>reference/staticfiles.md#static-files-staticfiles</code></summary>

````text
## Static Files - `StaticFiles`

You can use the `StaticFiles` class to serve static files, like JavaScript, CSS, images, etc.

Read more about it in the [FastAPI docs for Static Files](https://fastapi.tiangolo.com/tutorial/static-files/).

You can import it directly from `fastapi.staticfiles`:

```python
from fastapi.staticfiles import StaticFiles
```
````

</details>

<details><summary><code>tutorial/testing.md#separating-tests</code></summary>

```text
## Separating tests

In a real application, you probably would have your tests in a different file.

And your **FastAPI** application might also be composed of several files/modules, etc.
```

</details>

<details><summary><code>how-to/extending-openapi.md#normal-fastapi</code></summary>

```text
## Normal **FastAPI**

First, write all your **FastAPI** application as normally:
```

</details>

<details><summary><code>tutorial/security/first-steps.md#use-it</code></summary>

```text
## Use it

Now you can pass that `oauth2_scheme` in a dependency with `Depends`.


This dependency will provide a `str` that is assigned to the parameter `token` of the *path operation function*.

**FastAPI** will know that it can use this dependency to define a "security scheme" in the OpenAPI schema (and the automatic API docs).

/// note | Technical Details

**FastAPI** will know that it can use the class `OAuth2PasswordBearer` (declared in a dependency) to define the security scheme in OpenAPI because it inherits from `fastapi.security.oauth2.OAuth2`, which in turn inherits from `fastapi.security.base.SecurityBase`.

All the security utilities that integrate with OpenAPI (and the automatic API docs) inherit from `SecurityBase`, that's how **FastAPI** can know how to integrate them in OpenAPI.

///
```

</details>

---

## unans-0054 (borderline)

- **type:** unanswerable  
- **language:** pt  
- **filter scores:** grounded 3, self_contained 4, realistic 5

**Question:** Como posso implementar uma pesquisa de texto completo no banco de dados usando FastAPI?

**Expected answer:** A documentação do FastAPI não cobre isso.

**Corpus check:** blind judge score 3 of 5 that the docs answer it (raw 3); verdict: borderline. Judge's reason: The passages mention that FastAPI can be used with various SQL databases via SQLModel/SQLAlchemy, and they provide links to the SQLModel documentation. However, they do not provide a specific procedure or code example on how to implement 'full-text search' (pesquisa de texto completo) in the database. They only discuss general database usage. The question is clear, and a developer would ask this, but the answer is not fully grounded in the provided text.

Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):

<details><summary><code>project-generation.md#full-stack-fastapi-template-technology-stack-and-features</code></summary>

```text
## Full Stack FastAPI Template - Technology Stack and Features

- ⚡ [**FastAPI**](https://fastapi.tiangolo.com) for the Python backend API.
  - 🧰 [SQLModel](https://sqlmodel.tiangolo.com) for the Python SQL database interactions (ORM).
  - 🔍 [Pydantic](https://pydantic.dev/docs/), used by FastAPI, for the data validation and settings management.
  - 💾 [PostgreSQL](https://www.postgresql.org) as the SQL database.
- 🚀 [React](https://react.dev) for the frontend.
  - 💃 Using TypeScript, hooks, Vite, and other parts of a modern frontend stack.
  - 🎨 [Tailwind CSS](https://tailwindcss.com) and [shadcn/ui](https://ui.shadcn.com) for the frontend components.
  - 🤖 An automatically generated frontend client.
  - 🧪 [Playwright](https://playwright.dev) for End-to-End testing.
  - 🦇 Dark mode support.
- 🐋 [Docker Compose](https://www.docker.com) for development and production.
- 🔒 Secure password hashing by default.
- 🔑 JWT (JSON Web Token) authentication.
- 📫 Email based password recovery.
- ✅ Tests with [Pytest](https://pytest.org).
- 📞 [Traefik](https://traefik.io) as a reverse proxy / load balancer.
- 🚢 Deployment instructions using Docker Compose, including how to set up a frontend Traefik proxy to handle automatic HTTPS certificates.
- 🏭 CI (continuous integration) and CD (continuous deployment) based on GitHub Actions.
```

</details>

<details><summary><code>alternatives.md#used-by-fastapi</code></summary>

```text
## Used by **FastAPI**


```

</details>

<details><summary><code>help-fastapi.md#follow-the-author</code></summary>

```text
## Follow the author

You can follow [me (Sebastián Ramírez / `tiangolo`)](https://tiangolo.com), the author in a few places, to hear when I have news to share about FastAPI and friends:

* [@tiangolo on **GitHub**](https://github.com/tiangolo).
* [@tiangolo on **X (Twitter)**](https://x.com/tiangolo)
* [@tiangolo.com on **Bluesky**](https://bsky.app/profile/tiangolo.com)
* [@tiangolo on **LinkedIn**](https://www.linkedin.com/in/tiangolo/).
```

</details>

<details><summary><code>how-to/testing-database.md#testing-a-database</code></summary>

```text
## Testing a Database

You can study about databases, SQL, and SQLModel in the [SQLModel docs](https://sqlmodel.tiangolo.com/). 🤓

There's a mini [tutorial on using SQLModel with FastAPI](https://sqlmodel.tiangolo.com/tutorial/fastapi/). ✨

That tutorial includes a section about [testing SQL databases](https://sqlmodel.tiangolo.com/tutorial/fastapi/tests/). 😎
```

</details>

<details><summary><code>tutorial/sql-databases.md#sql-relational-databases</code></summary>

```text
## SQL (Relational) Databases

**FastAPI** doesn't require you to use a SQL (relational) database. But you can use **any database** that you want.

Here we'll see an example using [SQLModel](https://sqlmodel.tiangolo.com/).

**SQLModel** is built on top of [SQLAlchemy](https://www.sqlalchemy.org/) and Pydantic. It was made by the same author of **FastAPI** to be the perfect match for FastAPI applications that need to use **SQL databases**.

/// tip

You could use any other SQL or NoSQL database library you want (in some cases called <abbr title="Object Relational Mapper: a fancy term for a library where some classes represent SQL tables and instances represent rows in those tables">"ORMs"</abbr>), FastAPI doesn't force you to use anything. 😎

///

As SQLModel is based on SQLAlchemy, you can easily use **any database supported** by SQLAlchemy (which makes them also supported by SQLModel), like:

* PostgreSQL
* MySQL
* SQLite
* Oracle
* Microsoft SQL Server, etc.

In this example, we'll use **SQLite**, because it uses a single file and Python has integrated support. So, you can copy this example and run it as is.

Later, for your production application, you might want to use a database server like **PostgreSQL**.

/// tip

There is an official project generator with **FastAPI** and **PostgreSQL** including a frontend and more tools: [https://github.com/fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template)

///

This is a very simple and short tutorial, if you want to learn about databases in general, about SQL, or more advanced features, go to the [SQLModel docs](https://sqlmodel.tiangolo.com/).
```

</details>

<details><summary><code>how-to/extending-openapi.md#normal-fastapi</code></summary>

```text
## Normal **FastAPI**

First, write all your **FastAPI** application as normally:
```

</details>

<details><summary><code>features.md#fastapi-features</code></summary>

```text
## FastAPI features

**FastAPI** gives you the following:
```

</details>

<details><summary><code>reference/fastapi.md#fastapi-class</code></summary>

````text
## `FastAPI` class

Here's the reference information for the `FastAPI` class, with all its parameters, attributes and methods.

You can import the `FastAPI` class directly from `fastapi`:

```python
from fastapi import FastAPI
```
````

</details>

<details><summary><code>index.md#without-fastapi-cloud-cli</code></summary>

```text
## Without `fastapi-cloud-cli`

If you want to install FastAPI with the standard dependencies but without the `fastapi-cloud-cli`, you can install with `uv add "fastapi[standard-no-fastapi-cloud-cli]"`.
```

</details>
